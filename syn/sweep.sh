#!/usr/bin/env bash
# Phase 5 sweep: every (size, multiplier mode) in parallel, then collect.
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIGS=${CONFIGS:-"4 dsp|8 dsp|12 dsp|16 dsp|4 nodsp|8 nodsp|12 nodsp|16 nodsp"}
echo "$CONFIGS" | tr '|' '\n' | xargs -P "${JOBS:-4}" -I{} bash -c 'set -- {}; bash syn/run_syn.sh $1 $1 $2 > results/syn/run_${1}x${1}_$2.log 2>&1 || echo "run $1 $2 FAILED"'
python3 syn/collect.py
