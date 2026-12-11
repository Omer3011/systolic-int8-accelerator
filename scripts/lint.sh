#!/usr/bin/env bash
# Parse/lint every RTL file with all three tools (spec section 5).
#   lint.sh            -> all tops, default parameters, plus accel_top at several array sizes
#   lint.sh <top>      -> one top
set -euo pipefail
cd "$(dirname "$0")/.."
SRC=(rtl/pe.sv rtl/delay_line.sv rtl/systolic_core.sv rtl/sram_sdp.sv rtl/accel_top.sv)
TOPS=(${1:-pe systolic_core sram_sdp accel_top})
OUT=results/lint.log
mkdir -p results
{
  for TOP in "${TOPS[@]}"; do
    echo "== verilator --lint-only -Wall ($TOP)"
    verilator --lint-only -Wall -Wno-DECLFILENAME --top-module "$TOP" "${SRC[@]}"
    echo "OK"
    echo "== iverilog -g2012 ($TOP)"
    iverilog -g2012 -s "$TOP" -o /tmp/aiacc_lint.vvp "${SRC[@]}"
    echo "OK"
    echo "== yosys read_verilog -sv + hierarchy + proc ($TOP)"
    yosys -q -p "read_verilog -sv ${SRC[*]}; hierarchy -check -top $TOP; proc; check -assert"
    echo "OK"
  done
  if [ $# -eq 0 ]; then
    for RC in 1x1 3x5 8x8 12x3 16x16; do
      R=${RC%x*}; C=${RC#*x}
      echo "== verilator --lint-only -Wall (accel_top ROWS=$R COLS=$C)"
      verilator --lint-only -Wall -Wno-DECLFILENAME --top-module accel_top -GROWS="$R" -GCOLS="$C" "${SRC[@]}"
      echo "== yosys hierarchy (accel_top ROWS=$R COLS=$C)"
      yosys -q -p "read_verilog -sv ${SRC[*]}; chparam -set ROWS $R -set COLS $C accel_top; hierarchy -check -top accel_top; proc; check -assert"
      echo "OK"
    done
  fi
} 2>&1 | tee "$OUT"
