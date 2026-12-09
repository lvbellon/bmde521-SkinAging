#!/bin/bash
# Queue 2026-12-08f (Amendment 1): score Geneformer zero-shot like every other method
cd "$(dirname "$0")/.."
P=~/.venvs/skin-main/bin/python
export OMP_NUM_THREADS=4
log() { echo "$(date +%H:%M:%S) $*"; }
log "1. women-only probes + nulls"
$P -W ignore scripts/gur_women_eval.py --methods geneformer_d10 geneformer_d768 > logs/gur_women_geneformer.log 2>&1
log "2. Gur cells kept"
$P -W ignore scripts/evaluate_gur.py --methods geneformer_d10 --out gur_geneformer.csv > logs/gur_geneformer.log 2>&1
log "3. person-level CIs"
$P -W ignore scripts/gur_person_ci.py > logs/gur_person_ci.log 2>&1
log "4. person structure"
$P -W ignore scripts/person_structure.py > logs/person_structure.log 2>&1
log "ALL DONE"
