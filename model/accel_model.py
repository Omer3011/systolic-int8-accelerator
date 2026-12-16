"""Register-level, cycle-accurate model of accel_top (executable spec, section 4).

Composes: host port decode, three banked SRAMs (one write port, one registered
read-first read port each), the tile controller FSM, the WS core
(model.cycle_model.WSCoreModel) and the INT32 accumulate (read-modify-write)
pipeline. Every register in rtl/accel_top.sv has a counterpart here.
`step()` is one rising edge; `outputs()` is a function of state only.

Controller: a weight-load engine and an activation-stream engine (spec section 4.4).
    load engine   R edges per tile: WGT read issued, core w_load (bank t % NB) one edge later
    stream engine M edges per tile: ACT read issued, core in_valid (tag t % NB) one edge later
    A load of tile t starts when tile t-NB finished streaming DRAIN_MID = max(R+C-2,1) edges ago;
    a stream of tile t starts once its load has issued its last row (back-to-back if M > 1).
    After the last tile: DRAIN_LAST = R+C+1+PIPE_IN edges, then done rises with the last ACC write.
    NB = 1 (dbuf=False) gives the v1 schedule: load, stream, drain, load, ...
    PIPE_IN adds one register stage between the SRAM read data / flags and the core.
Output side: core row in state s -> ACC read at edge s (plus a capture stage) -> ACC write at edge s+1,
    acc[n*M+m] = (k == 0 ? 0 : acc[n*M+m]) + row   (32-bit wrap)
POSTPROC (spec 4.5): rows of the last K tile also enter a 6-stage pipeline
    (capture, bias add, shift+saturate, multiply, round-shift) and are written, clamped
    and packed as INT8, to the OUT buffer 5 edges after their ACC write.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cycle_model import WSCoreModel
from .driver import (AccelConfig, REGION_CSR, REGION_ACT, REGION_WGT, REGION_ACC, CSR_CTRL, CSR_M,
                     CSR_KT, CSR_NT, CSR_PERF_CYCLES, CSR_PERF_ACTIVE, CSR_ID, CSR_ACT_DEPTH,
                     CSR_W_DEPTH, CSR_ACC_DEPTH, CSR_FEATURES, ID_MAGIC, unpack_int8_words,
                     pack_int8_words, VIEW_OUT, VIEW_BIAS, CSR_PP_CTRL, CSR_PP_MULT, CSR_PP_SHIFT,
                     CSR_BIAS_DEPTH, PP_LATENCY)
from .golden import SAT18_MIN, SAT18_MAX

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
    out_we: bool
    perf_cycles: int
    perf_active: int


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
        self.NB = 2 if cfg.dbuf else 1
        self.pipe = 1 if cfg.pipe_in else 0
        self.drain_mid = max(R + C - 2, 1)
        self.pp = bool(cfg.postproc)
        self.drain_last = R + C + 1 + self.pipe + (PP_LATENCY if self.pp else 0)
        self.act = _Sram(cfg.act_depth, cfg.act_banks, 1 << cfg.act_bb)
        self.wgt = _Sram(cfg.w_depth, cfg.w_banks, 1 << cfg.w_bb)
        self.acc = _Sram(cfg.acc_depth, cfg.acc_banks, 1 << cfg.acc_bb)
        self.out = _Sram(cfg.acc_depth, cfg.out_banks, 1 << cfg.out_bb)
        self.bias = _Sram(cfg.bias_depth, cfg.cols, 1 << cfg.acc_bb)
        self.core = WSCoreModel(R, C, self.NB)
        self.reset()

    def reset(self):
        """Synchronous reset: every register; SRAM contents and read data are kept (as in RTL)."""
        self.core.reset()
        self.busy = self.done = False
        self.l_on = self.s_on = self.l_all = self.s_all = self.fin_on = False
        self.l_bank = self.s_bank = 0
        self.l_cnt = self.s_cnt = self.fin_cnt = self.l_k = self.l_n = self.s_k = self.s_n = 0
        self.inflight = self.ready = 0
        self.dcnt = [0] * self.NB
        self.act_base = self.w_base = 0
        # flags aligned with SRAM read data (c1) and, with PIPE_IN, the core input stage (p):
        # (in_valid, in_tag, w_load, w_bank)
        self.c1 = (False, 0, False, 0)
        self.p = (False, 0, False, 0)
        if not hasattr(self, "p_a"):  # pipelined SRAM data registers: not reset (as in RTL)
            self.p_a = [0] * (1 << self.cfg.act_bb)
            self.p_w = [0] * (1 << self.cfg.w_bb)
        self.reg_m = self.reg_kt = self.reg_nt = 0
        self.reg_relu = self.reg_mult = self.reg_shift = 0
        self.perf_cycles = self.perf_active = 0
        self.out_m = self.out_k = self.out_base = self.out_n = 0
        self.s1_valid = self.s1_first = self.s1_last = False
        # post-processing stages q1..q6: (valid, addr, per-column values); data not reset
        zero = [0] * self.cfg.cols
        self.q = [(False, 0, zero, zero)] + [(False, 0, zero)] * 5
        self.s1_addr = 0
        self.s1_row = np.zeros(self.cfg.cols, dtype=np.int64)
        self.host_rvalid = False
        self.rd_region = 0
        self.rd_bank = 0
        self.rd_view = 0
        self.rd_csr = 0
        self.rd_defined = False

    def _core_flags(self):
        return self.p if self.pipe else self.c1

    @property
    def core_in_valid(self):
        return self._core_flags()[0]

    @property
    def core_w_load(self):
        return self._core_flags()[2]

    # ------------------------------------------------------------- outputs
    def outputs(self) -> AccelOutputs:
        if self.rd_region == REGION_CSR:
            rdata = self.rd_csr
        elif not self.rd_defined:
            rdata = None
        elif self.rd_region == REGION_ACC and self.rd_view in (VIEW_OUT, VIEW_BIAS):
            mem = self.out if self.rd_view == VIEW_OUT else self.bias
            rdata = int(mem.rdata[self.rd_bank]) & M32 if self.pp else 0
        else:
            mem = {REGION_ACT: self.act, REGION_WGT: self.wgt, REGION_ACC: self.acc}[self.rd_region]
            rdata = int(mem.rdata[self.rd_bank]) & M32
        return AccelOutputs(
            busy=self.busy, done=self.done, host_rvalid=self.host_rvalid, host_rdata=rdata,
            core_in_valid=self.core_in_valid, core_w_load=self.core_w_load,
            core_out_valid=self.core.outputs().valid, acc_we=self.s1_valid, out_we=self.q[5][0],
            perf_cycles=self.perf_cycles, perf_active=self.perf_active)

    def _csr_value(self, idx: int) -> int:
        cfg = self.cfg
        return {
            CSR_CTRL: (int(self.done) << 1) | int(self.busy),
            CSR_M: self.reg_m, CSR_KT: self.reg_kt, CSR_NT: self.reg_nt,
            CSR_PERF_CYCLES: self.perf_cycles, CSR_PERF_ACTIVE: self.perf_active,
            CSR_ID: (ID_MAGIC << 16) | ((cfg.cols & 0xFF) << 8) | (cfg.rows & 0xFF),
            CSR_ACT_DEPTH: cfg.act_depth, CSR_W_DEPTH: cfg.w_depth, CSR_ACC_DEPTH: cfg.acc_depth,
            CSR_FEATURES: (int(self.pp) << 2) | (self.pipe << 1) | (self.NB - 1),
            CSR_PP_CTRL: self.reg_relu, CSR_PP_MULT: self.reg_mult, CSR_PP_SHIFT: self.reg_shift,
            CSR_BIAS_DEPTH: cfg.bias_depth if self.pp else 0,
        }.get(idx, 0)

    # ---------------------------------------------------------------- edge
    def step(self, addr: int = 0, wdata: int = 0, we: bool = False, re: bool = False):
        cfg = self.cfg
        R, C = cfg.rows, cfg.cols
        off_mask = (1 << cfg.off_w) - 1
        region = (addr >> cfg.off_w) & 3
        off = addr & off_mask
        wdata &= M32
        busy = self.busy
        csr_idx = off & 0xF
        view = (off >> (cfg.off_w - 2)) & 3
        is_out = region == REGION_ACC and view == VIEW_OUT
        is_bias = region == REGION_ACC and view == VIEW_BIAS
        is_acc = region == REGION_ACC and not (is_out or is_bias)

        def ent_bank(bb):
            return off >> bb, off & ((1 << bb) - 1)

        start_req = we and region == REGION_CSR and csr_idx == CSR_CTRL and (wdata & 1) and not busy
        zero_job = self.reg_m == 0 or self.reg_kt == 0 or self.reg_nt == 0
        core_out = self.core.outputs()

        # ---- SRAM read ports (busy: controller, idle: host). Read-first: before writes.
        def read(mem, en, entry):
            if en:
                row = mem.mem[entry & mem.mask]
                return [int(x) for x in row] + [0] * (len(mem.rdata) - mem.banks)
            return mem.rdata

        if busy:
            act_rd = read(self.act, self.s_on, self.act_base + self.s_cnt)
            wgt_rd = read(self.wgt, self.l_on, self.w_base + (R - 1) - self.l_cnt)
            acc_rd = read(self.acc, core_out.valid, self.out_base + self.out_m)
            bias_rd = read(self.bias, core_out.valid, self.out_n)
            out_rd = self.out.rdata
        else:
            e_a, _ = ent_bank(cfg.act_bb)
            e_w, _ = ent_bank(cfg.w_bb)
            e_c, _ = ent_bank(cfg.acc_bb)
            e_o, _ = ent_bank(cfg.out_bb)
            act_rd = read(self.act, re and region == REGION_ACT, e_a)
            wgt_rd = read(self.wgt, re and region == REGION_WGT, e_w)
            acc_rd = read(self.acc, re and is_acc, e_c)
            bias_rd = read(self.bias, re and is_bias, e_c)
            out_rd = read(self.out, re and is_out, e_o)

        # ---- SRAM writes: host -> ACT/WGT when idle; RMW pipeline -> ACC
        if we and not busy and region in (REGION_ACT, REGION_WGT):
            mem, bb = (self.act, cfg.act_bb) if region == REGION_ACT else (self.wgt, cfg.w_bb)
            e, b = ent_bank(bb)
            if b < mem.banks:
                mem.mem[e & mem.mask, b] = wdata
        if we and not busy and is_bias and self.pp:
            e, b = ent_bank(cfg.acc_bb)
            if b < C:
                self.bias.mem[e & self.bias.mask, b] = wdata
        old = [0] * C if self.s1_first else [to_s32(self.acc.rdata[j]) for j in range(C)]
        acc_wdata = [to_s32(old[j] + int(self.s1_row[j])) for j in range(C)]
        if self.s1_valid:
            for j in range(C):
                self.acc.mem[self.s1_addr & self.acc.mask, j] = acc_wdata[j] & M32
        q6v, q6a, q6d = self.q[5]
        if self.pp and q6v:
            lo = 0 if self.reg_relu else -128
            ys = [max(lo, min(127, v)) for v in q6d]
            for g, w in enumerate(pack_int8_words(ys, cfg.out_banks)):
                self.out.mem[q6a & self.out.mask, g] = w

        # ---- core edge (inputs: registered SRAM outputs, or the PIPE_IN stage)
        a_src, w_src = (self.p_a, self.p_w) if self.pipe else (self.act.rdata, self.wgt.rdata)
        iv, itag, wl, wbank = self._core_flags()
        in_a = np.array(unpack_int8_words(a_src, R), dtype=np.int64)
        w_row = np.array(unpack_int8_words(w_src, C), dtype=np.int64)
        self.core.step(in_valid=iv, in_a=in_a, w_load=wl, w_row=w_row, sel=itag, w_bank=wbank)

        # ---- host read capture
        n_rvalid = bool(re)
        if re:
            n_rd_region = region
            n_rd_bank = {REGION_CSR: 0, REGION_ACT: ent_bank(cfg.act_bb)[1],
                         REGION_WGT: ent_bank(cfg.w_bb)[1],
                         REGION_ACC: ent_bank(cfg.out_bb if is_out else cfg.acc_bb)[1]}[region]
            n_rd_view = view
            n_rd_csr = self._csr_value(csr_idx)
            n_rd_defined = not busy
        else:
            n_rd_region, n_rd_bank, n_rd_csr, n_rd_defined = self.rd_region, self.rd_bank, self.rd_csr, self.rd_defined
            n_rd_view = self.rd_view

        # ---- CSR registers
        n_m, n_kt, n_nt = self.reg_m, self.reg_kt, self.reg_nt
        if we and region == REGION_CSR and not busy:
            if csr_idx == CSR_M:
                n_m = wdata & M16
            elif csr_idx == CSR_KT:
                n_kt = wdata & M16
            elif csr_idx == CSR_NT:
                n_nt = wdata & M16
        n_relu, n_mult, n_shift = self.reg_relu, self.reg_mult, self.reg_shift
        if we and region == REGION_CSR and not busy and self.pp:
            if csr_idx == CSR_PP_CTRL:
                n_relu = wdata & 1
            elif csr_idx == CSR_PP_MULT:
                n_mult = wdata & M16
            elif csr_idx == CSR_PP_SHIFT:
                n_shift = wdata & 0x1F1F

        # ---- perf counters
        if start_req:
            n_pc, n_pa = 0, 0
        else:
            n_pc = (self.perf_cycles + 1) & M32 if busy else self.perf_cycles
            n_pa = (self.perf_active + 1) & M32 if self.core_in_valid else self.perf_active

        # ---- controller: load engine + stream engine (mirrors rtl/accel_top.sv)
        NB = self.NB
        n = dict(busy=self.busy, done=self.done, l_on=self.l_on, s_on=self.s_on, l_all=self.l_all,
                 s_all=self.s_all, fin_on=self.fin_on, l_bank=self.l_bank, s_bank=self.s_bank,
                 l_cnt=self.l_cnt, s_cnt=self.s_cnt, fin_cnt=self.fin_cnt, l_k=self.l_k, l_n=self.l_n,
                 s_k=self.s_k, s_n=self.s_n, inflight=self.inflight, ready=self.ready, dcnt=list(self.dcnt),
                 act_base=self.act_base, w_base=self.w_base)
        kt1, nt1, m1 = (self.reg_kt - 1) & M16, (self.reg_nt - 1) & M16, (self.reg_m - 1) & M16
        l_last_row = self.l_on and self.l_cnt == R - 1
        l_last_tile = self.l_k == kt1 and self.l_n == nt1
        s_last_row = self.s_on and self.s_cnt == m1
        s_last_tile = self.s_k == kt1 and self.s_n == nt1
        w_ready = self.ready != 0 or l_last_row
        nxt_lbank = (1 - self.l_bank) if NB == 2 else 0
        l_go_cont = l_last_row and not l_last_tile and self.inflight < NB and self.dcnt[nxt_lbank] <= 1
        l_go_idle = busy and not self.l_on and not self.l_all and self.inflight < NB and self.dcnt[self.l_bank] <= 1
        s_go_cont = s_last_row and not s_last_tile and self.reg_m != 1 and w_ready
        s_go_idle = busy and not self.s_on and not self.s_all and w_ready
        if not busy:
            if start_req:
                n.update(done=zero_job, busy=not zero_job, l_on=not zero_job, inflight=0 if zero_job else 1,
                         s_on=False, l_all=False, s_all=False, fin_on=False, l_bank=0, s_bank=0, l_cnt=0,
                         s_cnt=0, fin_cnt=0, l_k=0, l_n=0, s_k=0, s_n=0, ready=0, act_base=0, w_base=0,
                         dcnt=[0] * NB)
        else:
            if self.l_on:
                if l_last_row:
                    n["w_base"] = (self.w_base + R) & (cfg.w_depth - 1)
                    n["l_bank"] = nxt_lbank
                    if self.l_k == kt1:
                        n["l_k"], n["l_n"] = 0, (self.l_n + 1) & M16
                    else:
                        n["l_k"] = (self.l_k + 1) & M16
                    n["l_cnt"], n["l_on"] = 0, l_go_cont
                    if l_last_tile:
                        n["l_all"] = True
                else:
                    n["l_cnt"] = (self.l_cnt + 1) & M16
            elif l_go_idle:
                n["l_on"], n["l_cnt"] = True, 0
            if self.s_on:
                if s_last_row:
                    n["s_bank"] = (1 - self.s_bank) if NB == 2 else 0
                    if self.s_k == kt1:
                        n["s_k"], n["s_n"], n["act_base"] = 0, (self.s_n + 1) & M16, 0
                    else:
                        n["s_k"] = (self.s_k + 1) & M16
                        n["act_base"] = (self.act_base + self.reg_m) & (cfg.act_depth - 1)
                    n["s_cnt"], n["s_on"] = 0, s_go_cont
                    if s_last_tile:
                        n["s_all"], n["fin_on"], n["fin_cnt"] = True, True, 0
                else:
                    n["s_cnt"] = (self.s_cnt + 1) & M16
            elif s_go_idle:
                n["s_on"], n["s_cnt"] = True, 0
            for b in range(NB):
                if s_last_row and self.s_bank == b:
                    n["dcnt"][b] = self.drain_mid
                elif self.dcnt[b] != 0:
                    n["dcnt"][b] = self.dcnt[b] - 1
            n["inflight"] = self.inflight + int(l_go_cont or l_go_idle) - int(s_last_row)
            n["ready"] = self.ready + int(l_last_row) - int(s_go_cont or s_go_idle)
            if self.fin_on:
                if self.fin_cnt == self.drain_last - 1:
                    n["fin_on"], n["busy"], n["done"] = False, False, True
                else:
                    n["fin_cnt"] = self.fin_cnt + 1
            assert 0 <= n["inflight"] <= NB and 0 <= n["ready"] <= NB, "controller bookkeeping out of range"
        n_c1 = (bool(self.s_on), self.s_bank, bool(self.l_on), self.l_bank)
        n_p = self.c1
        n_pipe_a, n_pipe_w = list(self.act.rdata), list(self.wgt.rdata)

        # ---- output side: row counters + RMW capture stage
        o_m, o_k, o_base, o_n = self.out_m, self.out_k, self.out_base, self.out_n
        if start_req:
            o_m = o_k = o_base = o_n = 0
        elif core_out.valid:
            if self.out_m == ((self.reg_m - 1) & M16):
                o_m = 0
                if self.out_k == ((self.reg_kt - 1) & M16):
                    o_k = 0
                    o_base = (self.out_base + self.reg_m) & (cfg.acc_depth - 1)
                    o_n = (self.out_n + 1) & (cfg.bias_depth - 1)
                else:
                    o_k = (self.out_k + 1) & M16
            else:
                o_m = (self.out_m + 1) & M16
        n_s1_valid = core_out.valid
        n_s1_first = self.out_k == 0
        n_s1_last = self.out_k == ((self.reg_kt - 1) & M16)

        # ---- post-processing pipeline (data registers are unconditional, as in the RTL)
        pre, post = self.reg_shift & 0x1F, (self.reg_shift >> 8) & 0x1F
        rnd = (1 << (post - 1)) if post else 0
        q1, q2, q3, q4, q5, _ = self.q
        n_q = [(self.s1_valid and self.s1_last, self.s1_addr, acc_wdata,
                [to_s32(self.bias.rdata[j]) for j in range(C)]),
               (q1[0], q1[1], [to_s32(x + b) for x, b in zip(q1[2], q1[3])]),
               (q2[0], q2[1], [max(SAT18_MIN, min(SAT18_MAX, x >> pre)) for x in q2[2]]),
               (q3[0], q3[1], [t * self.reg_mult for t in q3[2]]),
               (q4[0], q4[1], [u + rnd for u in q4[2]]),
               (q5[0], q5[1], [w >> post for w in q5[2]])]
        n_s1_addr = (self.out_base + self.out_m) & (cfg.acc_depth - 1)
        n_s1_row = core_out.c.copy()

        # ---- commit
        self.act.rdata, self.wgt.rdata, self.acc.rdata = act_rd, wgt_rd, acc_rd
        self.out.rdata, self.bias.rdata = out_rd, bias_rd
        self.reg_relu, self.reg_mult, self.reg_shift = n_relu, n_mult, n_shift
        self.q = n_q if self.pp else self.q
        self.out_n, self.s1_last, self.rd_view = o_n, n_s1_last, n_rd_view
        self.host_rvalid, self.rd_region, self.rd_bank = n_rvalid, n_rd_region, n_rd_bank
        self.rd_csr, self.rd_defined = n_rd_csr, n_rd_defined
        self.reg_m, self.reg_kt, self.reg_nt = n_m, n_kt, n_nt
        self.perf_cycles, self.perf_active = n_pc, n_pa
        for key, v in n.items():
            setattr(self, key, v)
        self.c1, self.p, self.p_a, self.p_w = n_c1, n_p, n_pipe_a, n_pipe_w
        self.out_m, self.out_k, self.out_base = o_m, o_k, o_base
        self.s1_valid, self.s1_first, self.s1_addr, self.s1_row = n_s1_valid, n_s1_first, n_s1_addr, n_s1_row


def to_s32(w: int) -> int:
    w &= M32
    return w - (1 << 32) if w >> 31 else w
