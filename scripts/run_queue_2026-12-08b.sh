#!/bin/bash
# Queue 2026-12-08b: outside-field ideas (docs/notes_age_module_research.md), current 3,000-gene data. Run under caffeinate.
# Starts when run_queue_2026-12-08.sh prints ALL DONE.
#  v4  : person-structure distillation, no ages, Gur not in teacher   (lambda 10 x3 seeds, lambda 100 x1)
#  v4g : same with Gur in the teacher (transductive, still no ages)    (lambda 10 x3)
#  v2m : v2 + input mixup between people of similar age                (lambda 10 x3 + shuffled x3)
cd "$(dirname "$0")/.."
P=~/.venvs/skin-main/bin/python
log() { echo "$(date +%H:%M:%S) $*"; }
until grep -q "ALL DONE" logs/queue_2026-12-08.log 2>/dev/null; do sleep 60; done
log "start"
$P -W ignore scripts/run_scvi_age.py --version v4 --runs 10:0 10:0@1 10:0@2 100:0 > logs/scvi_age_v4.log 2>&1
$P -W ignore scripts/run_scvi_age.py --version v4g --runs 10:0 10:0@1 10:0@2 >> logs/scvi_age_v4.log 2>&1
$P -W ignore scripts/run_scvi_age.py --version v2m --runs 10:0 10:0@1 10:0@2 10:0:shuffled 10:0:shuffled@1 10:0:shuffled@2 > logs/scvi_age_v2m.log 2>&1
log "trained"
M="scvi_age4_la10_ad0 scvi_age4_la10_ad0_s1 scvi_age4_la10_ad0_s2 scvi_age4_la100_ad0 scvi_age4g_la10_ad0 scvi_age4g_la10_ad0_s1 scvi_age4g_la10_ad0_s2"
for sh in "" _shuffled; do for s in "" _s1 _s2; do M="$M scvi_age2m_la10_ad0${sh}${s}"; done; done
$P -W ignore scripts/evaluate_gur.py --methods $M --no-reference --out gur_v4.csv > logs/eval_v4.log 2>&1
$P -W ignore scripts/nonlinear_probe.py --methods $M --probes linear knn --no-reference --out results/tables/nonlinear_probe_v4.csv >> logs/eval_v4.log 2>&1
log "ALL DONE"
