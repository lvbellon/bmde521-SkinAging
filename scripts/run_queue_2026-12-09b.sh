#!/bin/zsh
# Amendment 4: SIDISH (GTEx bulk ages -> Gur cells), 2 bulk sets x 3 seeds, then scoring.
cd "$(dirname "$0")/.."
PY=~/.venvs/sidish/bin/python
L=~/bmde521_data/logs
for b in fibro skin; do for s in 0 1 2; do
  echo "== $b s$s $(date)"
  $PY -W ignore scripts/run_sidish_gtex.py --bulk $b --seed $s > $L/sidish_${b}_s$s.log 2>&1 || echo "FAILED $b s$s"
  grep -h "FALLBACK\|test_ci" $L/sidish_${b}_s$s.log | tail -3
done; done
~/.venvs/skin-main/bin/python -W ignore scripts/score_sidish_gtex.py
echo "QUEUE DONE $(date)"
