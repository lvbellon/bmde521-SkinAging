#!/bin/bash
# Queue 2026-12-08 (replaces run_overnight_2026-12-07.sh, which stalled because the Mac slept). Run under caffeinate.
# 1. let v3 lambda 10 seed 2 finish, then stop the long v3 grid (lambda 3 / 30 dropped for now)
# 2. v3 shuffled x3; v3b lambda 10 x3 + shuffled x3
# 3. score v3 / v3b on Gur
# 4. pv variant: PCA, Harmony, scVI x3, scVI-Age v2 / v3 / v3b lambda 10 x3 + shuffled; score
cd "$(dirname "$0")/.."
P=~/.venvs/skin-main/bin/python
log() { echo "$(date +%H:%M:%S) $*"; }
until [ "$(grep -cE '^[0-9:]+ scvi_age3_la10_ad0_s2 ' logs/scvi_age_v3.log)" -ge 1 ]; do sleep 20; done
pkill -f "run_scvi_age.py --version v3 --runs"; sleep 5
log "v3 grid stopped after lambda 10 seeds 0-2"
$P -W ignore scripts/run_scvi_age.py --version v3 --runs 10:0:shuffled 10:0:shuffled@1 10:0:shuffled@2 >> logs/scvi_age_v3.log 2>&1
$P -W ignore scripts/run_scvi_age.py --version v3b --runs 10:0 10:0@1 10:0@2 10:0:shuffled 10:0:shuffled@1 10:0:shuffled@2 > logs/scvi_age_v3b.log 2>&1
log "v3 / v3b trained"
V=""; for v in 3 3b; do for sh in "" _shuffled; do for s in "" _s1 _s2; do V="$V scvi_age${v}_la10_ad0${sh}${s}"; done; done; done
$P -W ignore scripts/evaluate_gur.py --methods $V --no-reference --out gur_v3.csv > logs/eval_v3.log 2>&1
$P -W ignore scripts/nonlinear_probe.py --methods $V --probes linear knn --no-reference --out results/tables/nonlinear_probe_v3.csv >> logs/eval_v3.log 2>&1
log "v3 / v3b scored"
export SKIN_GUR_VARIANT=pv
$P -W ignore scripts/run_gur_external.py run pca harmony > logs/pv_train.log 2>&1
$P -W ignore scripts/scvi_seeds_gur.py >> logs/pv_train.log 2>&1
for v in v2 v3 v3b; do
  $P -W ignore scripts/run_scvi_age.py --version $v --runs 10:0 10:0@1 10:0@2 10:0:shuffled >> logs/pv_train.log 2>&1
done
log "pv trained"
PV="unintegrated_pca_d10 harmony_d10 scvi_seed0 scvi_seed1 scvi_seed2"
for v in 2 3 3b; do PV="$PV scvi_age${v}_la10_ad0 scvi_age${v}_la10_ad0_s1 scvi_age${v}_la10_ad0_s2 scvi_age${v}_la10_ad0_shuffled"; done
$P -W ignore scripts/evaluate_gur.py --methods $PV --out gur_pv.csv > logs/eval_pv.log 2>&1
$P -W ignore scripts/nonlinear_probe.py --methods $PV --probes linear knn --out results/tables/nonlinear_probe_pv.csv >> logs/eval_pv.log 2>&1
log "ALL DONE"
