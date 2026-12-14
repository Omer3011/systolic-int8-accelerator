#!/usr/bin/env bash
# Phase 5 sweep: every (size, multiplier mode) in parallel, then collect.
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIGS=${CONFIGS:-"4 dsp d1p1|8 dsp d1p1|12 dsp d1p1|4 nodsp d1p1|8 nodsp d1p1|12 nodsp d1p1"}
# each config: "<size> <dsp|nodsp> [d<DBUF>p<PIPE_IN>]"
echo "$CONFIGS" | tr '|' '\n' | xargs -P "${JOBS:-4}" -I{} bash -c 'set -- {}; V=${3:-d1p1}; S=_$V; VARIANT=$V bash syn/run_syn.sh $1 $1 $2 > results/syn/run_${1}x${1}_$2$S.log 2>&1 || echo "run $1 $2 $V FAILED"'
python3 syn/collect.py
