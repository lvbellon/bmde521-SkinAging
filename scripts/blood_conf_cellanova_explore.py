"""EXPLORATORY (not pre-registered): CellANOVA on the Amendment 15 designed-confounding subsamples.

CellANOVA was dropped from Amendment 15 under the one-attempt rule (docs/amendment15_preregistration.md, section 9.1):
its calc_TE step stops at random with "ARPACK error 3" from scipy svds. Decided with the author on 2026-12-11, after
the drop and before any Amendment 15 result was seen, and started only after the primary score + compare had run:
  - same settings as the pre-registered CellANOVA run, except that a fold that fails with an ArpackError is retried
    with a new random start (np.random.seed(attempt), attempts 1-5);
  - embeddings live in <data>/blood/conf/emb_explore_cellanova/, scores in <data>/blood/conf/scores_explore/,
    tables in results/tables/blood_conf_explore_cellanova*; nothing here touches the primary tables;
  - reported in the supplement, labelled exploratory, whatever it shows.

Run (skin-main env, from the repo root):
  python scripts/blood_conf_cellanova_explore.py embed
  python scripts/blood_conf_cellanova_explore.py score
"""
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import blood_confounding as bc  # noqa: E402

from src import config  # noqa: E402

MAIN_EMB, MAIN_SCORES = bc.EMB, bc.SCORES
X_EMB = bc.CONF / "emb_explore_cellanova"
X_SCORES = bc.CONF / "scores_explore"
RERUN = bc.CONF / "cellanova_rerun_2026-12-11_NOT_PREREG"   # folds from the 2026-12-11 rerun (no retry needed)
TAGS = [bc.tag(lv, dr) for lv in bc.LEVELS for dr in bc.DRAWS]
OUT = config.TABLE_DIR / "blood_conf_explore_cellanova"


def seed_dir(t):
    """Explore folder for one subsample: obs files and every CellANOVA fold already on disk."""
    d = X_EMB / t
    d.mkdir(parents=True, exist_ok=True)
    for f in ("obs_names.npy", "obs.csv"):
        if not (d / f).exists():
            shutil.copy2(MAIN_EMB / t / f, d / f)
    for src in (MAIN_EMB / t, RERUN / t):
        for f in src.glob("cellanova_f*"):
            if not (d / f.name).exists():
                shutil.copy2(f, d / f.name)
    return d


def embed():
    from scipy.sparse.linalg import ArpackError

    from src import gpu_baselines as gb
    for t in TAGS:
        d = seed_dir(t)
        if all(bc.done(d, f"cellanova_f{k}") for k in range(bc.FOLDS)):
            bc.log(t, "all folds on disk")
            continue
        a, p = bc.load_subsample(t)
        assert (np.load(d / "obs_names.npy", allow_pickle=True).astype(str) == a.obs_names.values.astype(str)).all()
        f = p.set_index("person")
        for fold in range(bc.FOLDS):
            name = f"cellanova_f{fold}"
            if bc.done(d, name):
                continue
            pool = sorted(f.index[(f.r0 != fold) & (f.age_group == "young")].astype(str))
            b = a.copy()
            b.obs = b.obs[["person"]].copy()
            b.obs["dataset"] = b.obs.person.astype(str)
            t0 = time.time()
            for attempt in range(6):
                if attempt:
                    np.random.seed(attempt)
                try:
                    z, _ = gb.run_cellanova(b, n_pcs=10, control_pool=pool)
                    break
                except ArpackError as e:
                    bc.log(t, name, "attempt", attempt, "ArpackError:", str(e)[:60])
            else:
                bc.log(t, name, "FAILED after 6 attempts")
                continue
            bc.save(d, name, z, {"control_pool_people": len(pool), "seconds": time.time() - t0,
                                 "attempt": attempt, "exploratory": True})
            bc.log(t, name, round(time.time() - t0), "s, attempt", attempt)


def _point_to_explore():
    bc.EMB, bc.SCORES = X_EMB, X_SCORES


def _explore_oof(*job):
    """Worker processes import blood_confounding afresh: point them at the explore folders too."""
    _point_to_explore()
    return bc.cached_oof(*job)


def score(n_jobs=4):
    from joblib import Parallel, delayed
    missing = [t for t in TAGS if not all((X_EMB / t / f"cellanova_f{k}.npy").exists() for k in range(bc.FOLDS))]
    assert not missing, f"CellANOVA folds missing for {missing}"
    main = pd.read_csv(config.TABLE_DIR / "blood_conf.csv")
    # CellANOVA scores: the primary scoring code, pointed at the explore folders
    _point_to_explore()
    jobs = [(t, "cellanova", "fold", pr) for t in TAGS for pr in ("linear", "knn")]
    Parallel(n_jobs=n_jobs, verbose=5)(delayed(_explore_oof)(*j) for j in jobs)
    S = {(t, "cellanova", pr): bc.cached_oof(t, "cellanova", "fold", pr) for t, _, _, pr in jobs}
    # scVI scores: read from the primary cache (written by the primary score step)
    for t in TAGS:
        for m in ("scvi_s0", "scvi_s1", "scvi_s2"):
            for pr in ("linear", "knn"):
                S[(t, m, pr)] = pd.read_csv(MAIN_SCORES / f"{t}__{m}__{pr}.csv", index_col=0).iloc[:, 0]
    # trade-off metrics, fold 0, as in the primary step
    tm = []
    for t in TAGS:
        il, ari = bc.ilisi_ari(np.load(X_EMB / t / "cellanova_f0.npy"), bc.subsample_obs(t))
        tm.append(dict(level=t.split("_s")[0], iLISI=il, kmeans_ari_robust=ari))
    tm = pd.DataFrame(tm).groupby("level").mean()
    ref = pd.read_csv(config.TABLE_DIR / "blood_conf_tradeoff_runs.csv")
    ref = ref[ref.family == "scVI"].groupby("level")[["iLISI", "kmeans_ari_robust"]].mean()
    # bootstrap as in the primary step, CellANOVA and scVI on the same resamples (paired)
    fams = {"CellANOVA": ["cellanova"], "scVI": ["scvi_s0", "scvi_s1", "scvi_s2"]}
    rng = np.random.default_rng(15)
    rows, boot = [], {}
    for level in bc.LEVELS:
        lt = [bc.tag(level, dr) for dr in bc.DRAWS]
        P = {t: bc.people(t) for t in lt}
        for sex in bc.SEXES:
            st = {t: bc.strata_index(P[t], sex) for t in lt}
            B = {(f, pr): np.empty(bc.N_BOOT) for f in fams for pr in ("linear", "knn")}
            for i in range(bc.N_BOOT):
                idx = [(lt[j], {ds: (rng.integers(0, len(o), len(o)), rng.integers(0, len(y), len(y)))
                                for ds, (o, y) in st[lt[j]].items()}) for j in rng.choice(len(lt), len(lt))]
                for f, ms in fams.items():
                    mem = rng.integers(0, len(ms), len(idx))
                    for pr in ("linear", "knn"):
                        B[(f, pr)][i] = np.mean([bc.within_auc(S[(t, ms[mm], pr)], st[t], ix)
                                                 for (t, ix), mm in zip(idx, mem)])
            for pr in ("linear", "knn"):
                auc = np.mean([bc.within_auc(S[(t, "cellanova", pr)], st[t]) for t in lt])
                auc_scvi = main[(main.level == level) & (main.sex == sex) & (main.family == "scVI")
                                & (main.probe == pr)].auc.item()
                boot[(level, sex, pr)] = B[("CellANOVA", pr)]
                dif = B[("CellANOVA", pr)] - B[("scVI", pr)]
                rows.append(dict(level=level, sex=sex, probe=pr, auc=auc,
                                 ci_lo=np.percentile(B[("CellANOVA", pr)], 2.5),
                                 ci_hi=np.percentile(B[("CellANOVA", pr)], 97.5),
                                 diff_vs_scvi=auc - auc_scvi, diff_ci_lo=np.percentile(dif, 2.5),
                                 diff_ci_hi=np.percentile(dif, 97.5),
                                 iLISI=tm.loc[level, "iLISI"], kmeans_ari_robust=tm.loc[level, "kmeans_ari_robust"],
                                 passes_selection_rule=bool(
                                     tm.loc[level, "iLISI"] >= ref.loc[level, "iLISI"] - 0.02
                                     and tm.loc[level, "kmeans_ari_robust"] >= ref.loc[level, "kmeans_ari_robust"] - 0.02)))
            bc.log("bootstrap", level, sex)
    tab = pd.DataFrame(rows)
    for sex in bc.SEXES:   # comparison 2: strong minus balanced
        for pr in ("linear", "knn"):
            d = boot[("strong", sex, pr)] - boot[("balanced", sex, pr)]
            r = (tab.level == "strong") & (tab.sex == sex) & (tab.probe == pr)
            tab.loc[r, "strong_minus_balanced_ci_lo"] = np.percentile(d, 2.5)
            tab.loc[r, "strong_minus_balanced_ci_hi"] = np.percentile(d, 97.5)
    attempts = [json.loads((X_EMB / t / f"cellanova_f{k}.json").read_text()).get("attempt", 0)
                for t in TAGS for k in range(bc.FOLDS)]
    tab.to_csv(OUT.with_suffix(".csv"), index=False)
    md = ["# EXPLORATORY: CellANOVA on the Amendment 15 subsamples (not pre-registered)", "",
          "Dropped from the primary analysis (section 9.1). Same settings, except that folds failing with ARPACK "
          "error 3 were retried with a new random start. Paired bootstrap against scVI uses its own resamples "
          "(seed 15), so its CIs are not the primary ones. Supplement only.", "",
          f"Folds needing a retry: {sum(a > 0 for a in attempts)} of {len(attempts)}.", "",
          "| Level | Sex | Probe | AUC [95 % CI] | CellANOVA - scVI [95 % CI] | Passes selection rule |",
          "|---|---|---|---|---|---|"]
    for r in tab.itertuples():
        md.append(f"| {r.level} | {r.sex} | {r.probe} | {r.auc:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}] | "
                  f"{r.diff_vs_scvi:+.3f} [{r.diff_ci_lo:+.3f}, {r.diff_ci_hi:+.3f}] | {r.passes_selection_rule} |")
    OUT.with_suffix(".md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    step = sys.argv[1]
    {"embed": embed, "score": score}[step]()
