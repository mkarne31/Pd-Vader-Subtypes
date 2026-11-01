#!/usr/bin/env bash
# One-time install of CmdStan, the Stan compiler and sampler behind the LTJMM step (src/ltjmm).
# Takes about 10 minutes and roughly 1 GB in ~/.cmdstan. Needs a C++ toolchain:
#   macOS: xcode-select --install        Linux: sudo apt install build-essential
set -euo pipefail
python -m pip install cmdstanpy
python -m cmdstanpy.install_cmdstan --cores 4
python -c "import cmdstanpy; print('CmdStan ready at', cmdstanpy.cmdstan_path())"
# Then check the LTJMM model end to end:  python -m pytest tests/test_ltjmm.py -k fit
