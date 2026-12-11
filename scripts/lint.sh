#!/usr/bin/env bash
# Parse/lint every RTL file with all three tools (spec section 5).
set -euo pipefail
cd "$(dirname "$0")/.."
SRC=(rtl/pe.sv rtl/delay_line.sv rtl/systolic_core.sv)
TOP=${1:-systolic_core}
OUT=results/lint.log
mkdir -p results
{
  echo "== verilator --lint-only -Wall ($TOP)"
  verilator --lint-only -Wall -Wno-DECLFILENAME --top-module "$TOP" "${SRC[@]}"
  echo "OK"
  echo "== iverilog -g2012 ($TOP)"
  iverilog -g2012 -s "$TOP" -o /tmp/aiacc_lint.vvp "${SRC[@]}"
  echo "OK"
  echo "== yosys read_verilog -sv + hierarchy + proc ($TOP)"
  yosys -q -p "read_verilog -sv ${SRC[*]}; hierarchy -check -top $TOP; proc; check -assert"
  echo "OK"
} 2>&1 | tee "$OUT"
