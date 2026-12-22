"""Phase 2 H, blood arms (docs/p2_cellanova_combo_preregistration.md, written before this ran): CellANOVA's recovery on
top of the scCobra dataset adversary (scCobra-adv, Amendment 17), at all three designed-confounding levels.

| Step | What | Output (<data>/blood/conf/emb_h/<level>_s<draw>/) |
|---|---|---|
| adv | scCobra-adv (blood_sccobra_ca.run_ca, conditional=False); strong = copied from emb_a17, not retrained | sccobra_adv.npy |
| cnova | per CV fold: CellANOVA (integrate_key = person, pool = training-fold young people), Cmat = sccobra_adv | cnova_adv_f<k>.npy |
| score | A15/A17 scoring; comparisons B1-B3, Bonferroni over 3 | results/tables/p2_cnova_combo_blood*.csv/.md |

Usage (skin-main env, repo root):
  python scripts/p2_cnova_combo_blood.py adv   --levels balanced partial [--draws 0 1 2 3 4]
  python scripts/p2_cnova_combo_blood.py cnova --levels strong [--draws ...]
  python scripts/p2_cnova_combo_blood.py score
"""
import argparse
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

EMB_H = bc.CONF / "emb_h"
SCORES_H = bc.CONF / "scores_h"
EMB17, EXPLORE = bc.CONF / "emb_a17", bc.CONF / "emb_explore_cellanova"
FOLD_LIMIT_S = 3600


def tag_dir(t):
    d = EMB_H / t
    d.mkdir(parents=True, exist_ok=True)
    for f in ("obs_names.npy", "obs.csv"):
        if not (d / f).exists():
            shutil.copy2(bc.EMB / t / f, d / f)
    return d


def adv(levels, draws):
    import blood_sccobra_ca as a17
    for lv in levels:
        for dr in draws:
            t = bc.tag(lv, dr)
            d = tag_dir(t)
            if bc.done(d, "sccobra_adv"):
                continue
            if lv == "strong":                       # Amendment 17 embedding, not retrained
                for ext in (".npy", ".json"):
                    shutil.copy2(EMB17 / t / f"sccobra_adv{ext}", d / f"sccobra_adv{ext}")
                bc.log(t, "sccobra_adv copied from emb_a17")
                continue
            a, _ = bc.load_subsample(t)
            assert (np.load(d / "obs_names.npy", allow_pickle=True).astype(str) == a.obs_names.values.astype(str)).all()
            z, info = a17.run_ca(a, False)
            bc.save(d, "sccobra_adv", z, info)
            bc.log(t, "sccobra_adv", round(info["seconds"]), "s, epochs", info["epochs"])


def cnova(levels, draws):
    from scipy.sparse.linalg import ArpackError

    from src import gpu_baselines as gb
    for lv in levels:
        for dr in draws:
            t = bc.tag(lv, dr)
            d = tag_dir(t)
            if not bc.done(d, "sccobra_adv"):
                bc.log(t, "no sccobra_adv yet: skipped")
                continue
            if all(bc.done(d, f"cnova_adv_f{k}") for k in range(bc.FOLDS)):
                continue
            a, p = bc.load_subsample(t)
            assert (np.load(d / "obs_names.npy", allow_pickle=True).astype(str) == a.obs_names.values.astype(str)).all()
            z0 = np.load(d / "sccobra_adv.npy")
            f = p.set_index("person")
            for fold in range(bc.FOLDS):
                name = f"cnova_adv_f{fold}"
                if bc.done(d, name):
                    continue
                pool = sorted(f.index[(f.r0 != fold) & (f.age_group == "young")].astype(str))
                b = a.copy()
                b.obs = b.obs[["person"]].copy()
                b.obs["dataset"] = b.obs.person.astype(str)          # integrate_key = person, as in blood CellANOVA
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
                bc.save(d, name, z, {"control_pool_people": len(pool), "seconds": sec, "attempt": attempt})
                bc.log(t, name, round(sec), "s, attempt", attempt)
                if sec > FOLD_LIMIT_S:
                    raise SystemExit(f"{t}/{name} took {sec:.0f}s > 1 h: arm dropped (pre-registration)")


# ------------------------------------------------------------------ score
FAM = {   # family: (member, kind, embedding dir, score dir)
    "scVI": (["scvi_s0", "scvi_s1", "scvi_s2"], "plain", bc.EMB, bc.CONF / "scores"),
    "CellANOVA (Harmony)": (["cellanova"], "fold", EXPLORE, bc.CONF / "scores_explore"),
    "scCobra-adv": (["sccobra_adv"], "plain", EMB_H, SCORES_H),
    "CellANOVA on scCobra-adv": (["cnova_adv"], "fold", EMB_H, SCORES_H),
}
COMPARE = [("B1", "CellANOVA on scCobra-adv - scCobra-adv"), ("B2", "CellANOVA on scCobra-adv - scVI"),
           ("B3", "(strong - balanced): CellANOVA on scCobra-adv minus scCobra-adv")]


def _oof_in(emb, scores, *job):
    bc.EMB, bc.SCORES = emb, scores           # worker processes import blood_confounding afresh
    return bc.cached_oof(*job)


def complete(t):
    for f, (ms, k, emb, _) in FAM.items():
        for m in ms:
            if k == "fold" and not all((emb / t / f"{m}_f{i}.npy").exists() for i in range(bc.FOLDS)):
                return False
            if k == "plain" and not (emb / t / f"{m}.npy").exists():
                return False
    return True


def score(n_jobs=6):
    from joblib import Parallel, delayed
    tags = {lv: [bc.tag(lv, dr) for dr in bc.DRAWS if complete(bc.tag(lv, dr))] for lv in bc.LEVELS}
    bc.log("complete draws", {k: len(v) for k, v in tags.items()})
    jobs = [(emb, sc, t, m, k, pr) for lv in tags for t in tags[lv] for f, (ms, k, emb, sc) in FAM.items()
            for m in ms for pr in ("linear", "knn") if emb == EMB_H]
    Parallel(n_jobs=n_jobs, verbose=5)(delayed(_oof_in)(*j) for j in jobs)
    S = {}
    for lv in tags:
        for t in tags[lv]:
            for f, (ms, k, emb, sc) in FAM.items():
                for m in ms:
                    for pr in ("linear", "knn"):
                        S[(t, m, pr)] = pd.read_csv(sc / f"{t}__{m}__{pr}.csv", index_col=0).iloc[:, 0]
    # mixing (fold 0 for fold arms); scVI from the A15 trade-off table
    tm = []
    for lv in tags:
        for t in tags[lv]:
            obs = pd.read_csv(EMB_H / t / "obs.csv", index_col=0)
            for f in ("scCobra-adv", "CellANOVA on scCobra-adv"):
                ms, k, emb, _ = FAM[f]
                il, ari = bc.ilisi_ari(np.load(emb / t / (f"{ms[0]}_f0.npy" if k == "fold" else f"{ms[0]}.npy")), obs)
                tm.append(dict(level=lv, subsample=t, family=f, iLISI=il, kmeans_ari_robust=ari))
    a15 = pd.read_csv(config.TABLE_DIR / "blood_conf_tradeoff_runs.csv")
    a15 = a15[a15.family == "scVI"][["level", "subsample", "family", "iLISI", "kmeans_ari_robust"]]
    tm = pd.concat([pd.DataFrame(tm), a15[a15.subsample.isin([t for v in tags.values() for t in v])]])
    tm.to_csv(config.TABLE_DIR / "p2_cnova_combo_blood_tradeoff_runs.csv", index=False)
    agg = tm.groupby(["level", "family"])[["iLISI", "kmeans_ari_robust"]].mean()

    rng = np.random.default_rng(21)
    bonf = 0.05 / 3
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
                for f, (ms, k, _, _) in FAM.items():
                    mem = rng.integers(0, len(ms), len(idx))
                    for pr in ("linear", "knn"):
                        B[(f, pr)][i] = np.mean([bc.within_auc(S[(t, ms[mm], pr)], st[t], ix)
                                                 for (t, ix), mm in zip(idx, mem)])
            for pr in ("linear", "knn"):
                for f, (ms, k, _, _) in FAM.items():
                    boot[(lv, sex, f, pr)] = B[(f, pr)]
                    il = agg.loc[(lv, f)] if (lv, f) in agg.index else None
                    rows.append(dict(level=lv, sex=sex, probe=pr, family=f, n_draws=len(lt),
                                     auc=np.mean([bc.within_auc(S[(t, m, pr)], st[t]) for t in lt for m in ms]),
                                     ci_lo=np.percentile(B[(f, pr)], 2.5), ci_hi=np.percentile(B[(f, pr)], 97.5),
                                     iLISI=il.iLISI if il is not None else np.nan,
                                     kmeans_ari_robust=il.kmeans_ari_robust if il is not None else np.nan))
            bc.log("bootstrap", lv, sex)
    tab = pd.DataFrame(rows)
    tab.to_csv(config.TABLE_DIR / "p2_cnova_combo_blood.csv", index=False)

    def ci(d, lv=0.05):
        return np.percentile(d, 100 * lv / 2), np.percentile(d, 100 * (1 - lv / 2))
    diffs = []
    X, A, V = "CellANOVA on scCobra-adv", "scCobra-adv", "scVI"
    for sex in bc.SEXES:
        for pr in ("linear", "knn"):
            cand = {}
            if ("strong", sex, X, pr) in boot:
                cand["B1"] = boot[("strong", sex, X, pr)] - boot[("strong", sex, A, pr)]
                cand["B2"] = boot[("strong", sex, X, pr)] - boot[("strong", sex, V, pr)]
            if ("strong", sex, X, pr) in boot and ("balanced", sex, X, pr) in boot:
                cand["B3"] = ((boot[("strong", sex, X, pr)] - boot[("balanced", sex, X, pr)])
                              - (boot[("strong", sex, A, pr)] - boot[("balanced", sex, A, pr)]))
            for cid, name in COMPARE:
                if cid not in cand:
                    continue
                d = cand[cid]
                lo, hi = ci(d)
                alo, ahi = ci(d, bonf)
                diffs.append(dict(id=cid, comparison=name, sex=sex, probe=pr, diff=float(np.mean(d)),
                                  ci_lo=lo, ci_hi=hi, bonf_lo=alo, bonf_hi=ahi))
    dif = pd.DataFrame(diffs)
    dif.to_csv(config.TABLE_DIR / "p2_cnova_combo_blood_diff.csv", index=False)
    md = ["# Phase 2 H, blood: CellANOVA on scCobra-adv (generated by scripts/p2_cnova_combo_blood.py score)", "",
          "Pre-registered 2026-12-21 (docs/p2_cellanova_combo_preregistration.md). Draws scored per level: "
          + ", ".join(f"{k} {len(v)}/5" for k, v in tags.items()) + ".", "",
          "Reading rule: keeps more (less) age only if the Bonferroni CI is above (below) 0 in both sexes.", "",
          "| ID | Comparison (linear) | Sex | Diff | 95 % CI | Bonferroni CI |", "|---|---|---|---|---|---|"]
    for r in dif[dif.probe == "linear"].itertuples():
        md.append(f"| {r.id} | {r.comparison} | {r.sex} | {r.diff:+.3f} | [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | "
                  f"[{r.bonf_lo:+.3f}, {r.bonf_hi:+.3f}] |")
    md += ["", "| Level | Sex | Arm | AUC linear [95 % CI] | iLISI | robust ARI |", "|---|---|---|---|---|---|"]
    for r in tab[tab.probe == "linear"].itertuples():
        md.append(f"| {r.level} | {r.sex} | {r.family} | {r.auc:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}] | "
                  f"{r.iLISI:.3f} | {r.kmeans_ari_robust:.3f} |")
    (config.TABLE_DIR / "p2_cnova_combo_blood.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["adv", "cnova", "score"])
    ap.add_argument("--levels", nargs="+", default=list(bc.LEVELS))
    ap.add_argument("--draws", nargs="+", type=int, default=list(bc.DRAWS))
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    {"adv": lambda: adv(args.levels, args.draws), "cnova": lambda: cnova(args.levels, args.draws),
     "score": lambda: score(args.jobs)}[args.step]()
