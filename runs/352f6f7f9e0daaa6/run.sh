#!/bin/sh
# usage: PY=python sh runs/352f6f7f9e0daaa6/run.sh OUT   Replays the registered test on one GPU with 16 GB, about 30 minutes. From the repository root, at the commit of the plan.
set -e
o=$1; r=$(dirname "$0"); mkdir -p "$o"; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; six="example s0 s1 s2 s3 s4"
[ -f "$o/fresh.npz" ] || $PY runs/7e5263014253c0c0/grow.py "$o/fresh.npz" 24 1 8200000
[ -f "$o/long.npz" ] || $PY runs/8f514a5b0de170d1/grow.py "$o/long.npz" 10 8300000
arm() { a=$1; p=$2; shift 2; f="$o/$p.npz"; [ $p = arc ] && f=-; $PY "$r/arms.py" "$f" "$o/${a}_$p.npz" $a "$@" > "$o/${a}_$p.txt"; }
all() { arm $1 fresh $(seq 0 23); arm $1 long $(seq 0 9); arm $1 arc $six; }
all truth & t=$!
for a in note advice budget reading corners orders; do all $a; done
PYTHONPATH=. $PY "$r/recount.py" example s1 > "$o/recount.txt"
wait $t; PYTHONPATH=. $PY "$r/judge.py" "$o"
