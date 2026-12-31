#!/bin/sh
# usage: PY=python sh runs/d7583415b3a6bbb9/run.sh OUT   Replays the registered test on one GPU with 16 GB, about an hour. From the repository root. Growing the networks needs CuPy.
set -e
o=$1; r=runs/d7583415b3a6bbb9; mkdir -p "$o"; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -f "$o/panel.npz" ] || $PY runs/7e5263014253c0c0/grow.py "$o/panel.npz" 24 1 6800000
$PY $r/level.py "$o/panel.npz" "$o/follow.npz" follow .002 24 example
$PY $r/level.py "$o/panel.npz" "$o/parts.npz" parts example $(seq 0 23)
$PY $r/score.py "$o/panel.npz" "$o/note2.npz" .002 1024 example $(seq 0 23)
$PY $r/score.py "$o/panel.npz" "$o/note4.npz" .004 1024 example $(seq 0 11)
$PY $r/judge.py "$o"
