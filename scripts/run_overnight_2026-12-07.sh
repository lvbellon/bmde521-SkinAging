#!/bin/bash
# Overnight queue 2026-12-07 (branch eval/seed-variance). Waits for the running GPU queue and the pv build, then:
#  1. scores every new HVG-variant embedding on Gur (linear + kNN, person level)
#  2. trains on the HVG + person-variable gene variant (SKIN_GUR_VARIANT=pv)
#  3. scores the pv variant (with the Gur-alone reference on the new genes)
cd "$(dirname "$0")/.."
P=~/.venvs/skin-main/bin/python
log() { echo "$(date +%H:%M:%S) $*"; }

until [ "$(grep -c '^[0-9:]* scvi_age3b_' logs/scvi_age_v3b.log 2>/dev/null)" -ge 6 ]; do sleep 60; done
until grep -q CPU_DONE logs/seeds_cpu.log 2>/dev/null; do sleep 60; done
log "GPU + CPU queues done"

S=""; for k in 0 1 2 3 4 5 6 7 8 9; do S="$S scvi_seed$k"; done
A="scvi_age2_la10_ad0"; for k in 1 2 3 4 5 6 7 8 9; do A="$A scvi_age2_la10_ad0_s$k"; done
C="scvi_age2_la10_ad0_shuffled scvi_age2_la10_ad0_shuffled_s1 scvi_age2_la10_ad0_shuffled_s2 scvi_age_la0_ad0 scvi_age_la0_ad0_s1 scvi_age_la0_ad0_s2"
B="harmony_d10 harmony_d10_s0 harmony_d10_s1 harmony_d10_s2 sccobra sccobra_s0 sccobra_s1 sccobra_s2"
V=""
for v in 3 3b; do for la in 3 10 30; do for s in "" _s1 _s2; do
  for sh in "" _shuffled; do V="$V scvi_age${v}_la${la}_ad0${sh}${s}"; done; done; done; done
M="$S $A $C $B $V"
log "1. scoring HVG variant"
$P -W ignore scripts/evaluate_gur.py --methods $M --no-reference --out gur_seeds_all.csv > logs/eval_hvg_all.log 2>&1
$P -W ignore scripts/nonlinear_probe.py --methods $M --probes linear knn --no-reference \
   --out results/tables/nonlinear_probe_seeds_all.csv >> logs/eval_hvg_all.log 2>&1
log "1. done"

until [ -f ~/bmde521_data/processed/combined_pv_gur.json ]; do sleep 60; done
export SKIN_GUR_VARIANT=pv
log "2. training pv variant"
$P -W ignore scripts/run_gur_external.py run pca harmony > logs/pv_train.log 2>&1
$P -W ignore scripts/scvi_seeds_gur.py >> logs/pv_train.log 2>&1
for v in v2 v3 v3b; do
  $P -W ignore scripts/run_scvi_age.py --version $v --runs 10:0 10:0@1 10:0@2 10:0:shuffled >> logs/pv_train.log 2>&1
done
log "2. done"
PV="unintegrated_pca_d10 harmony_d10 scvi_seed0 scvi_seed1 scvi_seed2"
for v in 2 3 3b; do PV="$PV scvi_age${v}_la10_ad0 scvi_age${v}_la10_ad0_s1 scvi_age${v}_la10_ad0_s2 scvi_age${v}_la10_ad0_shuffled"; done
log "3. scoring pv variant"
$P -W ignore scripts/evaluate_gur.py --methods $PV --out gur_pv.csv > logs/eval_pv.log 2>&1
$P -W ignore scripts/nonlinear_probe.py --methods $PV --probes linear knn --out results/tables/nonlinear_probe_pv.csv >> logs/eval_pv.log 2>&1
log "ALL DONE"
