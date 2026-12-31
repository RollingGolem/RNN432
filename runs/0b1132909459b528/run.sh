#!/bin/sh
# usage: PY=python sh runs/0b1132909459b528/run.sh OUT   Replays the registered test on one GPU with 16 GB, about 50 minutes. From the repository root. Growing the networks needs CuPy.
set -e
o=$1; r=runs/0b1132909459b528; mkdir -p "$o"; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -f "$o/panel.npz" ] || $PY runs/7e5263014253c0c0/grow.py "$o/panel.npz" 24 1 7000000
$PY $r/follow.py "$o/follow.npz" 24
$PY $r/compare.py "$o/panel.npz" "$o/arc.npz" 6 0 example s0 s1 s2 s3 s4
$PY $r/compare.py "$o/panel.npz" "$o/new.npz" 16 8 $(seq 0 23)
$PY $r/judge.py "$o"
