#!/bin/sh
# usage: PY=python sh runs/7e5263014253c0c0/run.sh OUT   Replays the registered test on one GPU with 16 GB, about five minutes. From the repository root.
set -e
o=$1; r=runs/7e5263014253c0c0; mkdir -p "$o"; export OMP_NUM_THREADS=2
$PY $r/grow.py "$o/panel.npz" 192 96 6700000
$PY $r/calc.py "$o/panel.npz" "$o/small.npz" small &
$PY $r/ladder.py "$o/panel.npz" "$o/ladder.npz" none,order3,gauss3+sign,order3+sign,order3+sign+on,order5p3+sign 131072 64
wait
for j in 0 1 2 3 4; do $PY $r/switches.py "$o/panel.npz" "$o/switches$j.npz" $j 192; done
$PY $r/calc.py "$o/panel.npz" "$o/four_a.npz" four:0:48 &
$PY $r/calc.py "$o/panel.npz" "$o/four_b.npz" four:48:96
wait
$PY $r/calc.py "$o/panel.npz" "$o/rescue.npz" rescue &
$PY $r/calc.py "$o/panel.npz" "$o/noise.npz" noise
wait
$PY $r/score.py "$o"
