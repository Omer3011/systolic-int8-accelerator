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
      for V in 111 000 100 010 110 001; do   # (DBUF, PIPE_IN, POSTPROC)
        D=${V:0:1}; P=${V:1:1}; Q=${V:2:1}
        echo "== verilator --lint-only -Wall (accel_top ROWS=$R COLS=$C DBUF=$D PIPE_IN=$P POSTPROC=$Q)"
        verilator --lint-only -Wall -Wno-DECLFILENAME --top-module accel_top -GROWS="$R" -GCOLS="$C" -GDBUF="$D" -GPIPE_IN="$P" -GPOSTPROC="$Q" "${SRC[@]}"
        echo "== yosys hierarchy (accel_top ROWS=$R COLS=$C DBUF=$D PIPE_IN=$P POSTPROC=$Q)"
        yosys -q -p "read_verilog -sv ${SRC[*]}; chparam -set ROWS $R -set COLS $C -set DBUF $D -set PIPE_IN $P -set POSTPROC $Q accel_top; hierarchy -check -top accel_top; proc; check -assert"
        echo "OK"
      done
    done
    for WB in 1 2; do
      echo "== verilator --lint-only -Wall (pe WBANKS=$WB, systolic_core 3x5 WBANKS=$WB)"
      verilator --lint-only -Wall -Wno-DECLFILENAME --top-module pe -GWBANKS="$WB" "${SRC[@]}"
      verilator --lint-only -Wall -Wno-DECLFILENAME --top-module systolic_core -GROWS=3 -GCOLS=5 -GWBANKS="$WB" "${SRC[@]}"
      echo "OK"
    done
  fi
} 2>&1 | tee "$OUT"
