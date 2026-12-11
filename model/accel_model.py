"""Register-level, cycle-accurate model of accel_top (executable spec, section 4).

Composes: host port decode, three banked SRAMs (one write port, one registered
read-first read port each), the tile controller FSM, the WS core
(model.cycle_model.WSCoreModel) and the INT32 accumulate (read-modify-write)
pipeline. Every register in rtl/accel_top.sv has a counterpart here.
`step()` is one rising edge; `outputs()` is a function of state only.

Controller timeline for one tile (e = first STREAM edge):
    LOAD    R edges   WGT read issued; core w_load one edge later
    STREAM  M edges   ACT read issued; core in_valid one edge later (rows e+1 .. e+M)
    DRAIN   max(R+C-2,1) edges between tiles  -> next w_load at edge e+M+R+C-1 (earliest legal)
            R+C+1 edges after the last tile  -> done rises with the last ACC write (edge e+M+R+C)
Output side: core row in state s -> ACC read at edge s (plus a capture stage) -> ACC write at edge s+1,
    acc[n*M+m] = (k == 0 ? 0 : acc[n*M+m]) + row   (32-bit wrap)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cycle_model import WSCoreModel
from .driver import (AccelConfig, REGION_CSR, REGION_ACT, REGION_WGT, REGION_ACC, CSR_CTRL, CSR_M,
                     CSR_KT, CSR_NT, CSR_PERF_CYCLES, CSR_PERF_ACTIVE, CSR_ID, CSR_ACT_DEPTH,
                     CSR_W_DEPTH, CSR_ACC_DEPTH, ID_MAGIC, unpack_int8_words)

S_IDLE, S_LOAD, S_STREAM, S_DRAIN = 0, 1, 2, 3
M16 = 0xFFFF
M32 = 0xFFFFFFFF


@dataclass
class AccelOutputs:
    busy: bool
    done: bool
    host_rvalid: bool
    host_rdata: int | None   # None = undefined (memory read issued while busy)
    core_in_valid: bool      # probes, compared every cycle against the RTL
    core_w_load: bool
    core_out_valid: bool
    acc_we: bool
    perf_cycles: int
    perf_active: int
    state: int


class _Sram:
    """Banked SDP RAM: 32-bit banks, read-first, registered read data."""

    def __init__(self, depth: int, banks: int, padded: int):
        self.mem = np.zeros((depth, banks), dtype=np.int64)
        self.rdata = [0] * padded  # padded to 2**BB banks; extra banks read as 0
        self.banks = banks
        self.mask = depth - 1


class AccelModel:
    def __init__(self, cfg: AccelConfig):
        self.cfg = cfg
        R, C = cfg.rows, cfg.cols
        self.drain_mid = max(R + C - 2, 1)
        self.drain_last = R + C + 1
        self.act = _Sram(cfg.act_depth, cfg.act_banks, 1 << cfg.act_bb)
        self.wgt = _Sram(cfg.w_depth, cfg.w_banks, 1 << cfg.w_bb)
        self.acc = _Sram(cfg.acc_depth, cfg.acc_banks, 1 << cfg.acc_bb)
        self.core = WSCoreModel(R, C)
        self.reset()

    def reset(self):
        """Synchronous reset: every register; SRAM contents and read data are kept (as in RTL)."""
        self.core.reset()
        self.state = S_IDLE
        self.cnt = self.k_t = self.n_t = 0
        self.act_base = self.w_base = 0
        self.done = False
        self.core_in_valid = self.core_w_load = False
        self.reg_m = self.reg_kt = self.reg_nt = 0
        self.perf_cycles = self.perf_active = 0
        self.out_m = self.out_k = self.out_base = 0
        self.s1_valid = self.s1_first = False
        self.s1_addr = 0
        self.s1_row = np.zeros(self.cfg.cols, dtype=np.int64)
        self.host_rvalid = False
        self.rd_region = 0
        self.rd_bank = 0
        self.rd_csr = 0
        self.rd_defined = False

    # ------------------------------------------------------------- outputs
    def outputs(self) -> AccelOutputs:
        if self.rd_region == REGION_CSR:
            rdata = self.rd_csr
        elif not self.rd_defined:
            rdata = None
        else:
            mem = {REGION_ACT: self.act, REGION_WGT: self.wgt, REGION_ACC: self.acc}[self.rd_region]
            rdata = int(mem.rdata[self.rd_bank]) & M32
        return AccelOutputs(
            busy=self.state != S_IDLE, done=self.done, host_rvalid=self.host_rvalid, host_rdata=rdata,
            core_in_valid=self.core_in_valid, core_w_load=self.core_w_load,
            core_out_valid=self.core.outputs().valid, acc_we=self.s1_valid,
            perf_cycles=self.perf_cycles, perf_active=self.perf_active, state=self.state)

    def _csr_value(self, idx: int) -> int:
        cfg = self.cfg
        return {
            CSR_CTRL: (int(self.done) << 1) | int(self.state != S_IDLE),
            CSR_M: self.reg_m, CSR_KT: self.reg_kt, CSR_NT: self.reg_nt,
            CSR_PERF_CYCLES: self.perf_cycles, CSR_PERF_ACTIVE: self.perf_active,
            CSR_ID: (ID_MAGIC << 16) | ((cfg.cols & 0xFF) << 8) | (cfg.rows & 0xFF),
            CSR_ACT_DEPTH: cfg.act_depth, CSR_W_DEPTH: cfg.w_depth, CSR_ACC_DEPTH: cfg.acc_depth,
        }.get(idx, 0)

    # ---------------------------------------------------------------- edge
    def step(self, addr: int = 0, wdata: int = 0, we: bool = False, re: bool = False):
        cfg = self.cfg
        R, C = cfg.rows, cfg.cols
        off_mask = (1 << cfg.off_w) - 1
        region = (addr >> cfg.off_w) & 3
        off = addr & off_mask
        wdata &= M32
        busy = self.state != S_IDLE
        csr_idx = off & 0xF

        def ent_bank(bb):
            return off >> bb, off & ((1 << bb) - 1)

        start_req = we and region == REGION_CSR and csr_idx == CSR_CTRL and (wdata & 1) and not busy
        zero_job = self.reg_m == 0 or self.reg_kt == 0 or self.reg_nt == 0
        last_tile = self.k_t == ((self.reg_kt - 1) & M16) and self.n_t == ((self.reg_nt - 1) & M16)
        core_out = self.core.outputs()

        # ---- SRAM read ports (busy: controller, idle: host). Read-first: before writes.
        def read(mem, en, entry):
            if en:
                row = mem.mem[entry & mem.mask]
                return [int(x) for x in row] + [0] * (len(mem.rdata) - mem.banks)
            return mem.rdata

        if busy:
            act_rd = read(self.act, self.state == S_STREAM, self.act_base + self.cnt)
            wgt_rd = read(self.wgt, self.state == S_LOAD, self.w_base + (R - 1) - self.cnt)
            acc_rd = read(self.acc, core_out.valid, self.out_base + self.out_m)
        else:
            e_a, _ = ent_bank(cfg.act_bb)
            e_w, _ = ent_bank(cfg.w_bb)
            e_c, _ = ent_bank(cfg.acc_bb)
            act_rd = read(self.act, re and region == REGION_ACT, e_a)
            wgt_rd = read(self.wgt, re and region == REGION_WGT, e_w)
            acc_rd = read(self.acc, re and region == REGION_ACC, e_c)

        # ---- SRAM writes: host -> ACT/WGT when idle; RMW pipeline -> ACC
        if we and not busy and region in (REGION_ACT, REGION_WGT):
            mem, bb = (self.act, cfg.act_bb) if region == REGION_ACT else (self.wgt, cfg.w_bb)
            e, b = ent_bank(bb)
            if b < mem.banks:
                mem.mem[e & mem.mask, b] = wdata
        if self.s1_valid:
            old = [0] * C if self.s1_first else [to_s32(self.acc.rdata[j]) for j in range(C)]
            for j in range(C):
                self.acc.mem[self.s1_addr & self.acc.mask, j] = (old[j] + int(self.s1_row[j])) & M32

        # ---- core edge (inputs are the registered SRAM outputs)
        in_a = np.array(unpack_int8_words(self.act.rdata, R), dtype=np.int64)
        w_row = np.array(unpack_int8_words(self.wgt.rdata, C), dtype=np.int64)
        self.core.step(in_valid=self.core_in_valid, in_a=in_a, w_load=self.core_w_load, w_row=w_row)

        # ---- host read capture
        n_rvalid = bool(re)
        if re:
            n_rd_region = region
            n_rd_bank = {REGION_CSR: 0, REGION_ACT: ent_bank(cfg.act_bb)[1],
                         REGION_WGT: ent_bank(cfg.w_bb)[1], REGION_ACC: ent_bank(cfg.acc_bb)[1]}[region]
            n_rd_csr = self._csr_value(csr_idx)
            n_rd_defined = not busy
        else:
            n_rd_region, n_rd_bank, n_rd_csr, n_rd_defined = self.rd_region, self.rd_bank, self.rd_csr, self.rd_defined

        # ---- CSR registers
        n_m, n_kt, n_nt = self.reg_m, self.reg_kt, self.reg_nt
        if we and region == REGION_CSR and not busy:
            if csr_idx == CSR_M:
                n_m = wdata & M16
            elif csr_idx == CSR_KT:
                n_kt = wdata & M16
            elif csr_idx == CSR_NT:
                n_nt = wdata & M16

        # ---- perf counters
        if start_req:
            n_pc, n_pa = 0, 0
        else:
            n_pc = (self.perf_cycles + 1) & M32 if busy else self.perf_cycles
            n_pa = (self.perf_active + 1) & M32 if self.core_in_valid else self.perf_active

        # ---- controller FSM
        st, cnt, k_t, n_t = self.state, self.cnt, self.k_t, self.n_t
        act_base, w_base, done = self.act_base, self.w_base, self.done
        n_in_valid = self.state == S_STREAM
        n_w_load = self.state == S_LOAD
        if self.state == S_IDLE:
            if start_req:
                done = zero_job
                cnt = k_t = n_t = act_base = w_base = 0
                if not zero_job:
                    st = S_LOAD
        elif self.state == S_LOAD:
            if self.cnt == R - 1:
                st, cnt = S_STREAM, 0
            else:
                cnt = (self.cnt + 1) & M16
        elif self.state == S_STREAM:
            if self.cnt == ((self.reg_m - 1) & M16):
                st, cnt = S_DRAIN, 0
            else:
                cnt = (self.cnt + 1) & M16
        else:  # S_DRAIN
            if self.cnt == (self.drain_last - 1 if last_tile else self.drain_mid - 1):
                cnt = 0
                if last_tile:
                    st, done = S_IDLE, True
                else:
                    st = S_LOAD
                    w_base = (self.w_base + R) & (cfg.w_depth - 1)
                    if self.k_t == ((self.reg_kt - 1) & M16):
                        k_t, n_t, act_base = 0, (self.n_t + 1) & M16, 0
                    else:
                        k_t = (self.k_t + 1) & M16
                        act_base = (self.act_base + self.reg_m) & (cfg.act_depth - 1)
            else:
                cnt = (self.cnt + 1) & M16

        # ---- output side: row counters + RMW capture stage
        o_m, o_k, o_base = self.out_m, self.out_k, self.out_base
        if start_req:
            o_m = o_k = o_base = 0
        elif core_out.valid:
            if self.out_m == ((self.reg_m - 1) & M16):
                o_m = 0
                if self.out_k == ((self.reg_kt - 1) & M16):
                    o_k = 0
                    o_base = (self.out_base + self.reg_m) & (cfg.acc_depth - 1)
                else:
                    o_k = (self.out_k + 1) & M16
            else:
                o_m = (self.out_m + 1) & M16
        n_s1_valid = core_out.valid
        n_s1_first = self.out_k == 0
        n_s1_addr = (self.out_base + self.out_m) & (cfg.acc_depth - 1)
        n_s1_row = core_out.c.copy()

        # ---- commit
        self.act.rdata, self.wgt.rdata, self.acc.rdata = act_rd, wgt_rd, acc_rd
        self.host_rvalid, self.rd_region, self.rd_bank = n_rvalid, n_rd_region, n_rd_bank
        self.rd_csr, self.rd_defined = n_rd_csr, n_rd_defined
        self.reg_m, self.reg_kt, self.reg_nt = n_m, n_kt, n_nt
        self.perf_cycles, self.perf_active = n_pc, n_pa
        self.state, self.cnt, self.k_t, self.n_t = st, cnt, k_t, n_t
        self.act_base, self.w_base, self.done = act_base, w_base, done
        self.core_in_valid, self.core_w_load = n_in_valid, n_w_load
        self.out_m, self.out_k, self.out_base = o_m, o_k, o_base
        self.s1_valid, self.s1_first, self.s1_addr, self.s1_row = n_s1_valid, n_s1_first, n_s1_addr, n_s1_row


def to_s32(w: int) -> int:
    w &= M32
    return w - (1 << 32) if w >> 31 else w
