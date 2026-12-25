#!/bin/sh
# Grow the networks of the test frozen in runs/550058de5215ee25 on one GPU and score them with its unmodified verdict.py.
# About 12 minutes on a Colab T4. PY needs numpy, scipy, torch and cupy. OUT must not exist yet.
set -eu
d=$(dirname "$0"); PY=${PY:-python}; export PYTHONPATH=".:runs/550058de5215ee25"; OUT=${1:?where to grow}; mkdir "$OUT"
"$PY" "$d/grow.py" "$OUT"; "$PY" "$d/pushes.py" "$OUT"; "$PY" "$d/finish.py" "$OUT"
"$PY" runs/550058de5215ee25/verdict.py "$OUT"
