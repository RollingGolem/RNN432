#!/bin/sh
# usage: PY=python sh runs/8f514a5b0de170d1/run.sh OUT   Replays round two of the registered test on one GPU with 16 GB, about 25 minutes. From the repository root. Growing the networks needs CuPy.
set -e
o=$1; r=runs/8f514a5b0de170d1; mkdir -p "$o"; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -f "$o/panel.npz" ] || $PY $r/grow.py "$o/panel.npz" 10 7200000
$PY $r/along.py "$o/panel.npz" "$o/along.npz" $(seq 0 9)
$PY $r/judge.py "$o/along.npz"
