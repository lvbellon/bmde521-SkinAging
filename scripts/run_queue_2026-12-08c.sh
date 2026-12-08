#!/bin/bash
# Queue 2026-12-08c: women-only Gur score (scripts/gur_women_eval.py) for every embedding; null for seed-0 / single runs.
# Part 1 now (HVG variant, CPU); part 2 after queue b (new v4 / v2m rows + the pv variant).
cd "$(dirname "$0")/.."
P=~/.venvs/skin-main/bin/python
export OMP_NUM_THREADS=4
NULLRE='(reference_gur_pca50|unintegrated_pca_d10|harmony_d10|cellanova_d10|sccobra|scvi|scvi_seed0|.*_la[0-9]+_ad[0-9]+(_shuffled)?)'
log() { echo "$(date +%H:%M:%S) $*"; }
log "part 1: HVG variant"
$P -W ignore scripts/gur_women_eval.py --null-methods "$NULLRE" > logs/gur_women.log 2>&1
log "part 1 done"
until grep -q "ALL DONE" logs/queue_2026-12-08b.log 2>/dev/null; do sleep 60; done
$P -W ignore scripts/gur_women_eval.py --null-methods "$NULLRE" --no-reference >> logs/gur_women.log 2>&1
SKIN_GUR_VARIANT=pv $P -W ignore scripts/gur_women_eval.py --null-methods "$NULLRE" > logs/gur_women_pv.log 2>&1
log "ALL DONE"
