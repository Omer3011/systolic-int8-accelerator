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
)
for m in "${MUTANTS[@]}"; do
  IFS='|' read -r name file expr sel <<<"$m"
  rm -rf "$WORK" && cp -r rtl "$WORK"
  sed -i "$expr" "$WORK/$file"
  if cmp -s "rtl/$file" "$WORK/$file"; then echo "MUTANT $name: sed did not apply (script bug)"; FAILS=$((FAILS+1)); continue; fi
  if AIACC_RTL="$WORK" AIACC_BUILD=/tmp/aiacc_mut_build CORE_NGEMM=30 ARRAY_SIZES=4x4 \
       python -m pytest tb/run_rtl.py -k "$sel" -q -x >/tmp/aiacc_mut_$name.log 2>&1; then
    echo "MUTANT $name: SURVIVED (tests passed) -- weak testbench"; FAILS=$((FAILS+1))
  else
    echo "MUTANT $name: killed"
  fi
done
echo "surviving mutants: $FAILS"
exit $FAILS
