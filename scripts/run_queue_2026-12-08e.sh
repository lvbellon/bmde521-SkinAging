#!/bin/bash
# Queue 2026-12-08e: after queue b (v4 / v4g / v2m trained + scored), CPU only:
#  1. selection rule for every new version: iLISI + KMeans ARI (scib) and robust ARI vs lambda 0 (no age labels)
#  2. person-level CIs (women-only) for both gene sets; 3. person-structure metric (v4 / v4g circular)
cd "$(dirname "$0")/.."
P=~/.venvs/skin-main/bin/python
export OMP_NUM_THREADS=3
log() { echo "$(date +%H:%M:%S) $*"; }
until grep -q "ALL DONE" logs/queue_2026-12-08b.log 2>/dev/null; do sleep 60; done
log "1. selection rule"
$P -W ignore scripts/evaluate_scvi_age.py --skip-gur --out scvi_age_newversions \
   --prefixes scvi_age_la0_ad0 scvi_age3_ scvi_age3b_ scvi_age4_ scvi_age4g_ scvi_age2m_ > logs/rule_newversions.log 2>&1
$P -W ignore scripts/robust_celltype_metrics.py --table scvi_age_newversions --prefix scvi_age >> logs/rule_newversions.log 2>&1
log "2. CIs"
$P -W ignore scripts/gur_person_ci.py > logs/gur_person_ci.log 2>&1
until grep -q "ALL DONE" logs/queue_2026-12-08d.log 2>/dev/null; do sleep 60; done
SKIN_GUR_VARIANT=pv $P -W ignore scripts/gur_person_ci.py > logs/gur_person_ci_pv.log 2>&1
log "3. person structure"
$P -W ignore scripts/person_structure.py > logs/person_structure.log 2>&1
SKIN_GUR_VARIANT=pv $P -W ignore scripts/person_structure.py > logs/person_structure_pv.log 2>&1
log "ALL DONE"
