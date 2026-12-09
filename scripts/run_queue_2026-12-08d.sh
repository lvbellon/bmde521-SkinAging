#!/bin/bash
# Queue 2026-12-08d: 2 more shuffled-age seeds per version on the pv gene variant (code review finding 10),
# so real (3 seeds) and shuffled (3 seeds) match. Starts after queue b; then women-only scoring of the new runs.
cd "$(dirname "$0")/.."
P=~/.venvs/skin-main/bin/python
log() { echo "$(date +%H:%M:%S) $*"; }
until grep -q "ALL DONE" logs/queue_2026-12-08b.log 2>/dev/null; do sleep 60; done
export SKIN_GUR_VARIANT=pv
for v in v2 v3 v3b; do
  $P -W ignore scripts/run_scvi_age.py --version $v --runs 10:0:shuffled@1 10:0:shuffled@2 >> logs/pv_train.log 2>&1
done
log "pv shuffled seeds trained"
until grep -q "ALL DONE" logs/queue_2026-12-08c.log 2>/dev/null; do sleep 60; done
OMP_NUM_THREADS=4 $P -W ignore scripts/gur_women_eval.py --no-reference \
  --null-methods '(reference_gur_pca50|unintegrated_pca_d10|harmony_d10|scvi_seed0|.*_la[0-9]+_ad[0-9]+(_shuffled)?)' >> logs/gur_women_pv.log 2>&1
log "ALL DONE"
