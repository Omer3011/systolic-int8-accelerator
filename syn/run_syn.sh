#!/usr/bin/env bash
# Synthesis + place-and-route of accel_top for one array size.
#   syn/run_syn.sh ROWS COLS [dsp|nodsp] [seeds]
#   env VARIANT=d<DBUF>p<PIPE_IN>[q<POSTPROC>] (default d1p1; no q = POSTPROC 0) sets those
#   parameters; the output tag gets _<VARIANT>.
#   (Directories without a suffix are the Phase 5 runs of the v1 RTL, kept as the baseline.)
# ECP5 (LFE5U-85F-CABGA381): yosys synth_ecp5 -> nextpnr-ecp5 (real P&R; Fmax from its timing analysis).
# Xilinx xc7: yosys synth_xilinx resource estimate only (no P&R, no timing claimed).
# Outputs: results/syn/<tag>/{yosys_ecp5.log, stat_ecp5.txt, nextpnr_seed*.log, report_seed*.json, stat_xc7.txt}
set -euo pipefail
cd "$(dirname "$0")/.."
R=$1; C=$2; MODE=${3:-dsp}; SEEDS=${4:-"1 2 3"}
FREQ=${FREQ:-100}
DEPTH=${DEPTH:-1024}
VARIANT=${VARIANT:-d1p1}
[[ "$VARIANT" =~ ^d([01])p([01])(q([01]))?$ ]] || { echo "bad VARIANT=$VARIANT"; exit 2; }
SUFFIX="_$VARIANT"; VPARAMS="-set DBUF ${BASH_REMATCH[1]} -set PIPE_IN ${BASH_REMATCH[2]} -set POSTPROC ${BASH_REMATCH[4]:-0}"
TAG="accel_${R}x${C}_${MODE}${SUFFIX}"
OUT=results/syn/$TAG
WORK=${SYN_WORK:-$HOME/.cache/ai-acc/syn}/$TAG
mkdir -p "$OUT" "$WORK"
# Cap tool memory so an oversized design fails cleanly instead of taking down the WSL VM.
ulimit -v $(( ${SYN_MEM_GB:-6} * 1024 * 1024 ))
SRC="rtl/pe.sv rtl/delay_line.sv rtl/systolic_core.sv rtl/sram_sdp.sv rtl/accel_top.sv"
NODSP=""; [ "$MODE" = nodsp ] && NODSP="-nodsp"
PARAMS="chparam -set ROWS $R -set COLS $C -set ACT_DEPTH $DEPTH -set W_DEPTH $DEPTH -set ACC_DEPTH $DEPTH $VPARAMS accel_top"

echo "[$TAG] yosys synth_ecp5 $NODSP"
yosys -l "$OUT/yosys_ecp5.log" -q -p "read_verilog -sv $SRC; $PARAMS; synth_ecp5 -top accel_top $NODSP -json $WORK/ecp5.json; tee -o $OUT/stat_ecp5.txt stat"

for S in $SEEDS; do
  echo "[$TAG] nextpnr-ecp5 seed $S (target ${FREQ} MHz)"
  rm -f "$OUT/pnr_failed_seed$S.txt"
  if ! nextpnr-ecp5 --85k --package CABGA381 --json "$WORK/ecp5.json" --freq "$FREQ" --seed "$S" \
      --timing-allow-fail --report "$OUT/report_seed$S.json" -l "$OUT/nextpnr_seed$S.log" -q; then
    echo "[$TAG] nextpnr FAILED (seed $S)"
    grep -E "ERROR|Error" "$OUT/nextpnr_seed$S.log" | head -5 > "$OUT/pnr_failed_seed$S.txt" || true
    break   # a resource failure does not depend on the seed
  fi
done

echo "[$TAG] yosys synth_xilinx -family xc7 (estimate only)"
yosys -l "$WORK/yosys_xc7.log" -q -p "read_verilog -sv $SRC; $PARAMS; synth_xilinx -family xc7 -top accel_top $NODSP; tee -o $OUT/stat_xc7.txt stat"
echo "[$TAG] done"
