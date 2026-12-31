#!/bin/zsh
set -eu
cd "${0:A:h}/.."
exec .venv/bin/python -m hardware.deploy arm --guided --camera 0 --seconds 1 --gain 96 --identify --motion --sweep 64:96,48:64
