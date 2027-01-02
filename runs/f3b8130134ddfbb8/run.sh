#!/bin/sh
# usage: PY=python sh runs/f3b8130134ddfbb8/run.sh OUT   Replays the registered test on one GPU, about 5 minutes. From the repository root, at the commit of the plan.
set -e
o=$1; r=$(dirname "$0"); mkdir -p "$o"
[ -f "$o/fresh.npz" ] || $PY runs/7e5263014253c0c0/grow.py "$o/fresh.npz" 48 1 8500000
[ -f "$o/long.npz" ] || $PY runs/8f514a5b0de170d1/grow.py "$o/long.npz" 12 8600000
PYTHONPATH=. $PY "$r/score.py" "$o"
