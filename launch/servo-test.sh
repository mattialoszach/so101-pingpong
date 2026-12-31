#!/bin/zsh
set -eu
cd "${0:A:h}/.."
exec .venv/bin/python -m hardware.deploy arm --guided --camera 0 --seconds 1 --gain 96 --identify --sweep 96:32,64:32,48:32,96:64,64:64,64:96,48:64
