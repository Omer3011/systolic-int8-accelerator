#!/usr/bin/env bash
# Record tool versions used for every result in this repo.
cd "$(dirname "$0")/.."
mkdir -p results
{
  echo "date: $(date -u +%FT%TZ)"
  echo "host: $(uname -srm)"
  echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs)"
  echo "iverilog: $(iverilog -V 2>&1 | head -1)"
  echo "verilator: $(verilator --version)"
  echo "yosys: $(yosys -V)"
  echo "nextpnr-ecp5: $(nextpnr-ecp5 --version 2>&1 | head -1)"
  echo "g++: $(g++ --version | head -1)"
  echo "python: $(python --version 2>&1)"
  python -c "import cocotb, numpy, pytest; print('cocotb:', cocotb.__version__); print('numpy:', numpy.__version__); print('pytest:', pytest.__version__)"
} | tee results/env.txt
