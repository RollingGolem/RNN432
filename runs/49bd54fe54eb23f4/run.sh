#!/bin/sh
# usage: PY=python sh runs/RUN/run.sh OUT   Replays the registered test on one GPU with 16 GB, about 90 minutes, two arms at a time, the earlier notes alone for they need its memory. From the repository root. Growing the networks needs CuPy.
set -e
o=$1; r=$(dirname "$0"); mkdir -p "$o"; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; six="example s0 s1 s2 s3 s4"; ten="0 1 2 3 4 5 6 7 8 9"
[ -f "$o/fresh.npz" ] || $PY runs/7e5263014253c0c0/grow.py "$o/fresh.npz" 24 1 7300000
[ -f "$o/long.npz" ] || $PY runs/8f514a5b0de170d1/grow.py "$o/long.npz" 10 7400000
arm() { a=$1; p=$2; shift 2; f="$o/$p.npz"; [ $p = arc ] && f=-; $PY "$r/compare.py" "$f" "$o/${a}_$p.npz" $a "$@" > "$o/${a}_$p.txt"; }
{ arm new fresh $ten 10 11 12 13 14 15; arm clean fresh $(seq 0 23); arm clean long $ten; arm clean arc $six; } & one=$!
{ arm new long $ten; arm new arc $six; arm many arc example; arm one arc s0 s1 s2 s3 s4; arm one fresh 0 1 2 3; arm one long 0 1 2 3; } & two=$!
wait $one; wait $two
arm old fresh 0 1 2 3 4 5 6 7; arm old long $ten; arm old arc $six
$PY "$r/judge.py" "$o"
