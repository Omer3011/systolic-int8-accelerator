#!/usr/bin/env bash
# Testbench sanity: inject known bugs into a scratch copy of the RTL and
# confirm the regression FAILS for each. A mutant that passes = weak tests.
set -uo pipefail
cd "$(dirname "$0")/.."
source ~/.venvs/aiacc/bin/activate
WORK=/tmp/aiacc_mut
FAILS=0
# name | file | sed expression | pytest -k selector
MUTANTS=(
  "unsigned_mult|pe.sv|s/assign prod = a_in \* w_out;/assign prod = \$unsigned(a_in) * \$unsigned(w_out);/|pe"
  "no_valid_gate|pe.sv|s/p_out <= v_in ? mac : '0;/p_out <= mac;/|pe"
  "acc_16bit|pe.sv|s/assign mac  = p_in + ACC_W'(prod);/assign mac  = ACC_W'(\$signed(p_in[15:0] + prod));/|pe"
  "skew_off_by_one|systolic_core.sv|s/.DEPTH(k)) u_skew/.DEPTH(k + (k == ROWS-1 ? 1 : 0))) u_skew/|core and 4"
  "deskew_reversed|systolic_core.sv|s/.DEPTH(COLS - 1 - j)) u_deskew/.DEPTH(j)) u_deskew/|core and 4"
  "valid_from_bottom_left|systolic_core.sv|s/assign out_valid = v_q\[ROWS-1\]\[COLS-1\];/assign out_valid = v_q[ROWS-1][0];/|core and 4"
  # --- Phase 4: buffers, controller, accumulate, host port
  "sram_write_first|sram_sdp.sv|s/if (re) rdata <= mem\[raddr\];/if (re) rdata <= (we \&\& waddr == raddr) ? wdata : mem[raddr];/|sram"
  "acc_no_first_clear|accel_top.sv|s/(s1_first ? '0 : acc_rdata\[b\*32 +: 32\])/acc_rdata[b*32 +: 32]/|accel"
  "acc_no_rmw|accel_top.sv|s/(s1_first ? '0 : acc_rdata\[b\*32 +: 32\])/'0/|accel"
  "drain_mid_short|accel_top.sv|s/? ROWS + COLS - 2 : 1;/? ROWS + COLS - 3 : 1;/|accel"
  "drain_last_short|accel_top.sv|s/DRAIN_LAST = ROWS + COLS + 1;/DRAIN_LAST = ROWS + COLS;/|accel"
  "weight_order|accel_top.sv|s/w_base + W_AW'(ROWS - 1) - W_AW'(cnt)/w_base + W_AW'(cnt)/|accel"
  "act_base_stuck|accel_top.sv|s/act_base <= act_base + ACT_AW'(reg_m);/act_base <= act_base;/|accel"
  "out_base_stuck|accel_top.sv|s/out_base <= out_base + ACC_AW'(reg_m);/out_base <= out_base;/|accel"
  "write_while_busy|accel_top.sv|s/assign mem_wr_ok = host_we \&\& !busy;/assign mem_wr_ok = host_we;/|accel"
  "start_while_busy|accel_top.sv|s/assign start_req = host_we \&\& !busy \&\& /assign start_req = host_we \&\& /|accel"
  "perf_counts_idle|accel_top.sv|s/if (busy)          perf_cycles/if (1'b1)          perf_cycles/|accel"
  "acc_bank_select|accel_top.sv|s/REG_ACC: rd_bank_q <= 8'(acc_h_bank);/REG_ACC: rd_bank_q <= 8'(act_h_bank);/|accel"
)
for m in "${MUTANTS[@]}"; do
  IFS='|' read -r name file expr sel <<<"$m"
  rm -rf "$WORK" && cp -r rtl "$WORK"
  sed -i "$expr" "$WORK/$file"
  if cmp -s "rtl/$file" "$WORK/$file"; then echo "MUTANT $name: sed did not apply (script bug)"; FAILS=$((FAILS+1)); continue; fi
  if AIACC_RTL="$WORK" AIACC_BUILD=/tmp/aiacc_mut_build CORE_NGEMM=30 ACCEL_NJOBS=20 ARRAY_SIZES=4x4 \
       python -m pytest tb/run_rtl.py -k "$sel" -q -x >/tmp/aiacc_mut_$name.log 2>&1; then
    echo "MUTANT $name: SURVIVED (tests passed) -- weak testbench"; FAILS=$((FAILS+1))
  elif grep -qE 'FAIL=[1-9]' "/tmp/aiacc_mut_$name.log"; then
    why=$(grep -m1 -oE '(AssertionError|ProtocolError|TimeoutError).{0,100}' "/tmp/aiacc_mut_$name.log" | head -1)
    echo "MUTANT $name: killed -- $why"
  else  # pytest failed but no cocotb test failed: build error, not a real kill
    echo "MUTANT $name: NOT A TEST FAILURE (build/elaboration error?) -- see /tmp/aiacc_mut_$name.log"; FAILS=$((FAILS+1))
  fi
done
echo "surviving mutants: $FAILS"
exit $FAILS
