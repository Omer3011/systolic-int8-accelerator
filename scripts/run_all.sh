#!/usr/bin/env bash
# Full reproducible regression. Every number in docs/ comes from results/ written here.
# Run from WSL:  cd ~/ai-acc && bash scripts/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source ~/.venvs/aiacc/bin/activate
mkdir -p results
step() { echo; echo "######## $*"; }

step "environment";        bash scripts/check_env.sh
step "lint (3 tools)";     bash scripts/lint.sh
step "python models";      python -m pytest tb/test_models.py tb/test_accel_model.py tb/test_blocking.py -q -p no:cacheprovider 2>&1 | tee results/models.log
step "RTL: verilator";     SIM=verilator ARRAY_SIZES=4x4,8x8,12x12,16x16,3x5,1x4 python -m pytest tb/run_rtl.py -q -s -p no:cacheprovider 2>&1 \
                             | grep -E "TESTS=|\*\* test_|checked|bit-exact|utilization|latency|collisions|capacity:|while busy|ok$|passed|failed" | tee results/rtl_verilator.log
step "RTL: icarus";        SIM=icarus ARRAY_SIZES=4x4,8x8,3x5 CORE_NGEMM=200 ACCEL_NJOBS=20 python -m pytest tb/run_rtl.py -q -s -p no:cacheprovider 2>&1 \
                             | grep -E "TESTS=|\*\* test_|checked|bit-exact|passed|failed" | tee results/rtl_icarus.log
step "mutation check";     bash scripts/mutation_check.sh 2>&1 | tee results/mutation.log
step "waveform";           WAVES=1 TEST_FILTER=test_directed ARRAY_SIZES=4x4 AIACC_BUILD=/tmp/aiacc_waves \
                             python -m pytest tb/run_rtl.py -k core -q -p no:cacheprovider >/dev/null
                           cp /tmp/aiacc_waves/verilator/systolic_core_4x4/systolic_core_4x4.vcd docs/waves/core_4x4_directed.vcd
                           python scripts/vcd_wavefront.py docs/waves/core_4x4_directed.vcd docs/waves/core_4x4_wavefront.png 4 4 26
if [ "${RUN_SYN:-0}" = 1 ]; then
  step "synthesis + P&R sweep (ECP5-85F, xc7 estimate)"; bash syn/sweep.sh
fi
if [ "${RUN_BENCH:-0}" = 1 ]; then
  step "benchmarks (RTL cycles, CPU baselines, report)"
  BENCH=1 python -m pytest tb/run_rtl.py -k bench -q -s -p no:cacheprovider 2>&1 \
    | grep -E "bit-exact|Error|assert|TESTS=|passed|failed" | tee results/bench_rtl.log
  python bench/cpu_baselines.py 2>&1 | tee results/bench_cpu.log
  python bench/report.py > /dev/null
fi
echo; echo "ALL PASSED"
