#!/bin/zsh
# Two-wrist balancing, classic by default; add --controller rl-filter or rl-history for a learned one.
# --seconds 0 runs until Q or Esc in the camera window.
# Run launch/wiggle.sh first and pass its results, for example:
#   ./launch/wrist-balance.sh --camera-delay-periods 3 --right-low 0.4 --tip-low -0.8
set -eu
cd "${0:A:h}/.."
exec .venv/bin/python -m hardware.deploy arm --guided --camera 0 --gain 96 --controller wrist --seconds 2 "$@"
