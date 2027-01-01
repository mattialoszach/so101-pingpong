#!/bin/zsh
# Arm without a ball: level the arm, wiggle the wrist 1.4 degrees, measure the camera delay.
set -eu
cd "${0:A:h}/.."
exec .venv/bin/python -m hardware.deploy arm --wiggle "$@"
