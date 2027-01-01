#!/bin/sh
# usage: PY=python sh runs/b5df477574934fff/run.sh OUT   Replays the registered test on one GPU with 16 GB, about 20 minutes. From the repository root, at the commit of the plan. The registered notes are written by the library of their study, fbc061c5.
set -e
o=$1; r=$(dirname "$0"); mkdir -p "$o/old"; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; six="example s0 s1 s2 s3 s4"
[ -f "$o/fresh.npz" ] || $PY runs/7e5263014253c0c0/grow.py "$o/fresh.npz" 24 1 7800000
[ -f "$o/long.npz" ] || $PY runs/8f514a5b0de170d1/grow.py "$o/long.npz" 10 7900000
git archive fbc061c5 az data/models.npz | tar -x -C "$o/old"
arm() { a=$1; p=$2; shift 2; f="$o/$p.npz"; [ $p = arc ] && f=-; lib=.; [ $a = old ] && lib="$o/old"; PYTHONPATH="$lib" $PY "$r/compare.py" "$f" "$o/${a}_$p.npz" $a "$@" > "$o/${a}_$p.txt"; }
all() { arm $1 fresh $(seq 0 ${FRESH:-23}); arm $1 long $(seq 0 ${LONG:-9}); arm $1 arc $six; }
all truth & t=$!
for a in new old clean bends refine; do all $a; done
arm single arc $six
PYTHONPATH=. $PY "$r/tally.py" example s1 > "$o/tally.txt"
wait $t; $PY "$r/judge.py" "$o"
