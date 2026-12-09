#!/bin/bash
# Queue 2026-12-09 (Amendment 2): age-mix reweighted scVI + equal-weight resample control, 3 seeds each; scored like
# every other method (women-only Gur AUC + CIs, kNN, Gur cells kept, person structure, selection rule, meta-analysis)
cd "$(dirname "$0")/.."
P=~/.venvs/skin-main/bin/python
log() { echo "$(date +%H:%M:%S) $*"; }
R="scvi_reweight_s0 scvi_reweight_s1 scvi_reweight_s2 scvi_resample_s0 scvi_resample_s1 scvi_resample_s2"
log "1. train"
$P -W ignore scripts/run_age_reweight.py > logs/age_reweight_train.log 2>&1 || { log "train FAILED"; exit 1; }
export OMP_NUM_THREADS=4
log "2. women-only probes + nulls"
$P -W ignore scripts/gur_women_eval.py --methods $R > logs/gur_women_reweight.log 2>&1
log "3. Gur cells kept"
$P -W ignore scripts/evaluate_gur.py --methods $R --out gur_reweight.csv --no-reference > logs/gur_reweight.log 2>&1
log "4. selection rule"
$P -W ignore scripts/reweight_rule.py > logs/age_reweight_rule.log 2>&1
log "5. person-level CIs"
$P -W ignore scripts/gur_person_ci.py > logs/gur_person_ci.log 2>&1
log "6. person structure"
$P -W ignore scripts/person_structure.py > logs/person_structure.log 2>&1
log "7. meta-analysis + scorecard"
$P -W ignore scripts/meta_analysis.py > logs/meta_analysis.log 2>&1
$P -W ignore scripts/scorecard.py > logs/scorecard.log 2>&1
log "ALL DONE"
