#!/bin/sh
# usage: PY=python sh runs/79f886dd7feb6687/run.sh OUT   Replays the test of tie-lines on other networks and copies, about 20 minutes on one GPU with 16 GB. From the repository root, at the commit of this plan.
set -e
o=$1; r=$(dirname "$0"); first=runs/b5df477574934fff; s="$o/scripts"; mkdir -p "$s"; cp $first/judge.py $first/tally.py "$s"
sed 's/base = 19 \* 10\*\*7/base = 23 * 10**7/' $first/compare.py > "$s/compare.py"; sed 's/ 7800000$/ 8000000/; s/ 7900000$/ 8100000/' $first/run.sh > "$s/run.sh"
for x in "compare.py base = 23" "run.sh 24 1 8000000" "run.sh 10 8100000"; do grep -q "${x#* }" "$s/${x%% *}"; done  # other copies, other starts
sh "$s/run.sh" "$o"; $PY "$r/gain.py" "$o" "$s"
