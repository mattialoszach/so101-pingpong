#!/bin/zsh
# Balance on the arm. --controller classic (default), rl-filter, rl-history, rl-smooth or rl-fast.
# --seconds 0 runs until Q or Esc in the camera window. Run launch/wiggle.sh first after any change to the mount.
set -eu
cd "${0:A:h}/.."
exec .venv/bin/python -m hardware.deploy arm "$@"
