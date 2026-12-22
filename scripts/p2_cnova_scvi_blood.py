"""Phase 2 H2 (docs/p2_cnova_scvi_blood_preregistration.md, written before this ran): CellANOVA's recovery on top of
scVI (scvi_s0) in blood, strong and balanced levels. Same code path as H (p2_cnova_combo_blood.py).

Usage (skin-main env, repo root):
  python scripts/p2_cnova_scvi_blood.py cnova --levels strong
  python scripts/p2_cnova_scvi_blood.py score
Output: <data>/blood/conf/emb_h2/<tag>/cnova_scvi_f<k>.npy; results/tables/p2_cnova_scvi_blood*.csv/.md
"""
import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import blood_confounding as bc  # noqa: E402
import p2_cnova_combo_blood as h  # noqa: E402

from src import config  # noqa: E402

EMB_H2, SCORES_H2 = bc.CONF / "emb_h2", bc.CONF / "scores_h2"
LEVELS = ("balanced", "strong")
BASE = "scvi_s0"


def tag_dir(t):
    d = EMB_H2 / t
    d.mkdir(parents=True, exist_ok=True)
    for f in ("obs_names.npy", "obs.csv"):
        if not (d / f).exists():
            shutil.copy2(bc.EMB / t / f, d / f)
    return d


def cnova(levels, draws):
    from scipy.sparse.linalg import ArpackError

    from src import gpu_baselines as gb
    for lv in levels:
        for dr in draws:
            t = bc.tag(lv, dr)
            d = tag_dir(t)
            if all(bc.done(d, f"cnova_scvi_f{k}") for k in range(bc.FOLDS)):
                continue
            a, p = bc.load_subsample(t)
            assert (np.load(d / "obs_names.npy", allow_pickle=True).astype(str) == a.obs_names.values.astype(str)).all()
            z0 = np.load(bc.EMB / t / f"{BASE}.npy")
            f = p.set_index("person")
            for fold in range(bc.FOLDS):
                name = f"cnova_scvi_f{fold}"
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
                        z, _ = gb.run_cellanova(b, n_pcs=10, control_pool=pool, cell_state=z0)
                        break
                    except ArpackError as e:
                        bc.log(t, name, "attempt", attempt, "ArpackError:", str(e)[:60])
                else:
                    bc.log(t, name, "FAILED after 6 attempts")
                    continue
                sec = time.time() - t0
                bc.save(d, name, z, {"control_pool_people": len(pool), "seconds": sec, "attempt": attempt, "base": BASE})
                bc.log(t, name, round(sec), "s, attempt", attempt)
                if sec > h.FOLD_LIMIT_S:
                    raise SystemExit(f"{t}/{name} took {sec:.0f}s > 1 h: arm dropped (pre-registration)")


FAM = {   # family: (members, kind, embedding dir, score dir)
    "scVI (scvi_s0)": ([BASE], "plain", bc.EMB, bc.CONF / "scores"),
    "CellANOVA on scVI": (["cnova_scvi"], "fold", EMB_H2, SCORES_H2),
    "CellANOVA on scCobra-adv": (["cnova_adv"], "fold", h.EMB_H, h.SCORES_H),
}
X, V, A = "CellANOVA on scVI", "scVI (scvi_s0)", "CellANOVA on scCobra-adv"


def complete(t):
    return all((emb / t / f"{m}_f{i}.npy").exists() if k == "fold" else (emb / t / f"{m}.npy").exists()
               for f, (ms, k, emb, _) in FAM.items() for m in ms for i in range(bc.FOLDS))


def score(n_jobs=6):
    from joblib import Parallel, delayed
    tags = {lv: [bc.tag(lv, dr) for dr in bc.DRAWS if complete(bc.tag(lv, dr))] for lv in LEVELS}
    bc.log("complete draws", {k: len(v) for k, v in tags.items()})
    jobs = [(EMB_H2, SCORES_H2, t, "cnova_scvi", "fold", pr) for lv in tags for t in tags[lv] for pr in ("linear", "knn")]
    Parallel(n_jobs=n_jobs, verbose=5)(delayed(h._oof_in)(*j) for j in jobs)
    S = {(t, m, pr): pd.read_csv(sc / f"{t}__{m}__{pr}.csv", index_col=0).iloc[:, 0]
         for lv in tags for t in tags[lv] for f, (ms, k, emb, sc) in FAM.items() for m in ms for pr in ("linear", "knn")}
    tm = []
    for lv in tags:
        for t in tags[lv]:
            obs = pd.read_csv(EMB_H2 / t / "obs.csv", index_col=0)
            il, ari = bc.ilisi_ari(np.load(EMB_H2 / t / "cnova_scvi_f0.npy"), obs)
            tm.append(dict(level=lv, subsample=t, family=X, iLISI=il, kmeans_ari_robust=ari))
    tm = pd.DataFrame(tm)
    tm.to_csv(config.TABLE_DIR / "p2_cnova_scvi_blood_tradeoff_runs.csv", index=False)
    agg = tm.groupby("level")[["iLISI", "kmeans_ari_robust"]].mean()
    rng = np.random.default_rng(21)
    rows, boot = [], {}
    for lv, lt in tags.items():
        if not lt:
            continue
        P = {t: bc.people(t) for t in lt}
        for sex in bc.SEXES:
            st = {t: bc.strata_index(P[t], sex) for t in lt}
            B = {(f, pr): np.empty(bc.N_BOOT) for f in FAM for pr in ("linear", "knn")}
            for i in range(bc.N_BOOT):
                idx = [(lt[j], {ds: (rng.integers(0, len(o), len(o)), rng.integers(0, len(y), len(y)))
                                for ds, (o, y) in st[lt[j]].items()}) for j in rng.choice(len(lt), len(lt))]
                for f, (ms, _, _, _) in FAM.items():
                    for pr in ("linear", "knn"):
                        B[(f, pr)][i] = np.mean([bc.within_auc(S[(t, ms[0], pr)], st[t], ix) for t, ix in idx])
            for pr in ("linear", "knn"):
                for f, (ms, _, _, _) in FAM.items():
                    boot[(lv, sex, f, pr)] = B[(f, pr)]
                    rows.append(dict(level=lv, sex=sex, probe=pr, family=f, n_draws=len(lt),
                                     auc=np.mean([bc.within_auc(S[(t, ms[0], pr)], st[t]) for t in lt]),
                                     ci_lo=np.percentile(B[(f, pr)], 2.5), ci_hi=np.percentile(B[(f, pr)], 97.5),
                                     iLISI=agg.loc[lv, "iLISI"] if f == X else np.nan,
                                     kmeans_ari_robust=agg.loc[lv, "kmeans_ari_robust"] if f == X else np.nan))
            bc.log("bootstrap", lv, sex)
    tab = pd.DataFrame(rows)
    tab.to_csv(config.TABLE_DIR / "p2_cnova_scvi_blood.csv", index=False)
    bonf = 0.05 / 3
    diffs = []
    for sex in bc.SEXES:
        for pr in ("linear", "knn"):
            cand = {}
            if ("strong", sex, X, pr) in boot:
                cand["C1"] = ("CellANOVA on scVI - scVI (scvi_s0), strong", boot[("strong", sex, X, pr)] - boot[("strong", sex, V, pr)])
                cand["C2"] = ("CellANOVA on scVI - CellANOVA on scCobra-adv, strong",
                              boot[("strong", sex, X, pr)] - boot[("strong", sex, A, pr)])
            if ("balanced", sex, X, pr) in boot and ("strong", sex, X, pr) in boot:
                cand["C3"] = ("(strong - balanced): CellANOVA on scVI minus scVI (scvi_s0)",
                              (boot[("strong", sex, X, pr)] - boot[("balanced", sex, X, pr)])
                              - (boot[("strong", sex, V, pr)] - boot[("balanced", sex, V, pr)]))
            for cid, (name, d) in cand.items():
                diffs.append(dict(id=cid, comparison=name, sex=sex, probe=pr, diff=float(np.mean(d)),
                                  ci_lo=np.percentile(d, 2.5), ci_hi=np.percentile(d, 97.5),
                                  bonf_lo=np.percentile(d, 100 * bonf / 2), bonf_hi=np.percentile(d, 100 * (1 - bonf / 2))))
    dif = pd.DataFrame(diffs)
    dif.to_csv(config.TABLE_DIR / "p2_cnova_scvi_blood_diff.csv", index=False)
    md = ["# Phase 2 H2, blood: CellANOVA on scVI (generated by scripts/p2_cnova_scvi_blood.py score)", "",
          "Pre-registered 2026-12-22 (docs/p2_cnova_scvi_blood_preregistration.md). Draws per level: "
          + ", ".join(f"{k} {len(v)}/5" for k, v in tags.items()) + ".", "",
          "| ID | Comparison | Sex | Probe | Diff | 95 % CI | Bonferroni CI |", "|---|---|---|---|---|---|---|"]
    for r in dif.itertuples():
        md.append(f"| {r.id} | {r.comparison} | {r.sex} | {r.probe} | {r.diff:+.3f} | [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | "
                  f"[{r.bonf_lo:+.3f}, {r.bonf_hi:+.3f}] |")
    md += ["", "| Level | Sex | Arm | AUC linear [95 % CI] | iLISI | robust ARI |", "|---|---|---|---|---|---|"]
    for r in tab[tab.probe == "linear"].itertuples():
        md.append(f"| {r.level} | {r.sex} | {r.family} | {r.auc:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}] | "
                  f"{r.iLISI:.3f} | {r.kmeans_ari_robust:.3f} |")
    (config.TABLE_DIR / "p2_cnova_scvi_blood.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["cnova", "score"])
    ap.add_argument("--levels", nargs="+", default=list(LEVELS))
    ap.add_argument("--draws", nargs="+", type=int, default=list(bc.DRAWS))
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    cnova(args.levels, args.draws) if args.step == "cnova" else score(args.jobs)
