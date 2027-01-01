#!/bin/sh
# usage: PY=python sh runs/26a004521042bd8b/run.sh OUT   Replays the registered test on one GPU with 16 GB, about 20 minutes. From the repository root, at the commit of the plan. The earlier notes are written by the library of their study, d5232a87.
set -e
o=$1; r=$(dirname "$0"); mkdir -p "$o/old"; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; six="example s0 s1 s2 s3 s4"
[ -f "$o/fresh.npz" ] || $PY runs/7e5263014253c0c0/grow.py "$o/fresh.npz" 24 1 7600000
[ -f "$o/long.npz" ] || $PY runs/8f514a5b0de170d1/grow.py "$o/long.npz" 10 7700000
git archive d5232a87 az data/models.npz | tar -x -C "$o/old"
arm() { a=$1; p=$2; shift 2; f="$o/$p.npz"; [ $p = arc ] && f=-; lib=.; [ $a = old ] && lib="$o/old"; PYTHONPATH="$lib" $PY "$r/compare.py" "$f" "$o/${a}_$p.npz" $a "$@" > "$o/${a}_$p.txt"; }
for a in new old clean truth; do arm $a fresh $(seq 0 23); arm $a long $(seq 0 9); arm $a arc $six; done
arm single arc $six
PYTHONPATH=. $PY "$r/tally.py" example > "$o/tally.txt"
$PY "$r/judge.py" "$o"
