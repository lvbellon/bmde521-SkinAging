"""Phase 2 A (docs/p2_young_anchor_preregistration.md, written before this ran): a correction learned only from
young people (present in both datasets) vs the same correction learned from everyone, in the Amendment 15 blood
designed-confounding benchmark (CD8 T cells, OneK1K + AIDA, 3 levels x 5 draws, repeat-0 CV folds).

| Step | What | Output |
|---|---|---|
| embed | per subsample and fold, from the label-free pca_d10: mnn_young, mnn_all, mnn_random, shift_young (AIDA corrected onto OneK1K; anchors = training-fold people only) | <data>/blood/conf/emb_ya/<tag>/<arm>_f<k>.npy |
| score | within-dataset AUC per sex (linear, kNN), 4,000 bootstraps (seed 22), A1-A3 with Bonferroni over 3; PCA, Harmony, scVI from Amendment 15 | results/tables/p2_young_anchor*.csv/.md |

Usage (skin-main env, repo root): python scripts/p2_young_anchor.py embed|score
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import blood_confounding as bc  # noqa: E402

from src import config  # noqa: E402

EMB_YA, SCORES_YA = bc.CONF / "emb_ya", bc.CONF / "scores_ya"
A15_EMB, A15_SCORES = bc.EMB, bc.CONF / "scores"
ARMS = ("mnn_young", "mnn_all", "mnn_random", "shift_young")
K_MNN, K_SMOOTH, MIN_PAIRS = 20, 50, 100


def mnn_correct(z, is2, anchor):
    """Correct dataset-2 cells onto dataset 1 with MNN pairs found among anchor cells only."""
    i1, i2 = np.where(~is2 & anchor)[0], np.where(is2 & anchor)[0]
    n12 = NearestNeighbors(n_neighbors=K_MNN).fit(z[i1]).kneighbors(z[i2], return_distance=False)  # 2 -> 1
    n21 = NearestNeighbors(n_neighbors=K_MNN).fit(z[i2]).kneighbors(z[i1], return_distance=False)  # 1 -> 2
    m12 = sparse.csr_matrix((np.ones(n12.size), (np.repeat(np.arange(len(i2)), K_MNN), n12.ravel())),
                            shape=(len(i2), len(i1)))
    m21 = sparse.csr_matrix((np.ones(n21.size), (n21.ravel(), np.repeat(np.arange(len(i1)), K_MNN))),
                            shape=(len(i2), len(i1)))
    mutual = m12.multiply(m21).tocoo()                       # rows: dataset-2 anchor cell, cols: dataset-1 partner
    n_pairs = mutual.nnz
    if n_pairs < MIN_PAIRS:
        return None, dict(pairs=int(n_pairs))
    rows, cols = mutual.row, mutual.col
    anchored = np.unique(rows)
    diff = z[i1[cols]] - z[i2[rows]]
    sums = np.zeros((len(i2), z.shape[1]))
    np.add.at(sums, rows, diff)
    cnt = np.bincount(rows, minlength=len(i2))
    vec = sums[anchored] / cnt[anchored, None]
    pos = z[i2[anchored]]
    all2 = np.where(is2)[0]
    dist, idx = NearestNeighbors(n_neighbors=min(K_SMOOTH, len(anchored))).fit(pos).kneighbors(z[all2])
    h = np.median(dist)
    w = np.exp(-(dist / h) ** 2)
    w /= w.sum(1, keepdims=True)
    out = z.copy()
    out[all2] = z[all2] + (w[:, :, None] * vec[idx]).sum(1)
    return out, dict(pairs=int(n_pairs), anchored_cells=int(len(anchored)), bandwidth=float(h))


def shift_correct(z, is2, anchor, persons):
    """One rigid shift: dataset-1 minus dataset-2 mean of the anchor people's person means."""
    df = pd.DataFrame(z).assign(person=persons, ds2=is2)[anchor]
    pm = df.groupby(["ds2", "person"]).mean()
    s = pm.loc[False].mean().values - pm.loc[True].mean().values
    out = z.copy()
    out[is2] += s
    return out, dict(shift_norm=float(np.linalg.norm(s)))


def embed():
    log_rows = []
    for t in [bc.tag(lv, dr) for lv in bc.LEVELS for dr in bc.DRAWS]:
        d = EMB_YA / t
        d.mkdir(parents=True, exist_ok=True)
        for f in ("obs_names.npy", "obs.csv"):
            if not (d / f).exists():
                shutil.copy2(A15_EMB / t / f, d / f)
        obs = pd.read_csv(d / "obs.csv", index_col=0)
        z = np.load(A15_EMB / t / "pca_d10.npy").astype(np.float64)
        assert len(z) == len(obs)
        p = bc.people(t).set_index("person")
        p.index = p.index.astype(str)
        persons = obs.person.astype(str).values
        is2 = (obs.dataset == bc.DS2).values
        for fold in range(bc.FOLDS):
            train = p.index[p.r0 != fold]
            young = p.index[(p.r0 != fold) & (p.age_group == "young")]
            rng = np.random.default_rng(fold)                       # pre-registered: seed = fold
            rand = []
            for ds in (bc.DS1, bc.DS2):
                n = int((p.loc[young, "dataset"] == ds).sum())
                cand = np.array(sorted(train[p.loc[train, "dataset"] == ds]))
                rand += list(rng.choice(cand, n, replace=False))
            sets = {"mnn_young": young, "mnn_all": train, "mnn_random": pd.Index(rand), "shift_young": young}
            for arm, who in sets.items():
                name = f"{arm}_f{fold}"
                if bc.done(d, name):
                    continue
                anchor = np.isin(persons, np.asarray(who, dtype=str))
                if arm == "shift_young":
                    zc, info = shift_correct(z, is2, anchor, persons)
                else:
                    zc, info = mnn_correct(z, is2, anchor)
                info.update(anchor_people=int(len(who)), anchor_cells=int(anchor.sum()))
                log_rows.append(dict(subsample=t, fold=fold, arm=arm, **info))
                if zc is None:
                    bc.log(t, name, "FAILED: too few MNN pairs", info)
                    continue
                bc.save(d, name, zc, info)
        bc.log(t, "done", pd.DataFrame([r for r in log_rows if r["subsample"] == t]).groupby("arm")
               .agg({"anchor_people": "mean", **({"pairs": "mean"} if any("pairs" in r for r in log_rows) else {})})
               .round(0).to_dict())
    if log_rows:
        pd.DataFrame(log_rows).to_csv(config.TABLE_DIR / "p2_young_anchor_runs.csv", index=False)


# ------------------------------------------------------------------ score
FAM = {   # family: (members, kind, embedding dir, score dir)
    "No integration (PCA)": (["pca_d10"], "plain", A15_EMB, A15_SCORES),
    "Harmony": (["harmony_s0", "harmony_s1", "harmony_s2"], "plain", A15_EMB, A15_SCORES),
    "scVI": (["scvi_s0", "scvi_s1", "scvi_s2"], "plain", A15_EMB, A15_SCORES),
    "MNN, young anchors": (["mnn_young"], "fold", EMB_YA, SCORES_YA),
    "MNN, all anchors": (["mnn_all"], "fold", EMB_YA, SCORES_YA),
    "MNN, random anchors": (["mnn_random"], "fold", EMB_YA, SCORES_YA),
    "Shift, young anchors": (["shift_young"], "fold", EMB_YA, SCORES_YA),
}
Y, ALL, RND = "MNN, young anchors", "MNN, all anchors", "MNN, random anchors"
COMPARE = [("A1", Y, ALL, "strong", 3), ("A2", Y, RND, "strong", 3), ("A3", Y, "scVI", "strong", 3)]
SECONDARY = ([(f"S_{lv}_{b}", Y, b, lv, 1) for lv in ("balanced", "partial") for b in (ALL, RND, "scVI")]
             + [(f"S_{lv}_pca", Y, "No integration (PCA)", lv, 1) for lv in bc.LEVELS]
             + [(f"S_{lv}_shift", "Shift, young anchors", "No integration (PCA)", lv, 1) for lv in bc.LEVELS])


def _oof_in(emb, scores, *job):
    bc.EMB, bc.SCORES = emb, scores           # worker processes import blood_confounding afresh
    return bc.cached_oof(*job)


def score(n_jobs=6):
    from joblib import Parallel, delayed
    tags = {lv: [bc.tag(lv, dr) for dr in bc.DRAWS] for lv in bc.LEVELS}
    for lv, lt in tags.items():
        for t in lt:
            for f, (ms, k, emb, _) in FAM.items():
                for m in ms:
                    ok = all((emb / t / f"{m}_f{i}.npy").exists() for i in range(bc.FOLDS)) if k == "fold" \
                        else (emb / t / f"{m}.npy").exists()
                    assert ok, f"{t} {m} incomplete: arm cannot be scored (pre-registration)"
    jobs = [(emb, sc, t, m, k, pr) for lv in tags for t in tags[lv] for f, (ms, k, emb, sc) in FAM.items()
            for m in ms for pr in ("linear", "knn") if emb == EMB_YA]
    Parallel(n_jobs=n_jobs, verbose=5)(delayed(_oof_in)(*j) for j in jobs)
    S = {(t, m, pr): pd.read_csv(sc / f"{t}__{m}__{pr}.csv", index_col=0).iloc[:, 0]
         for lv in tags for t in tags[lv] for f, (ms, k, emb, sc) in FAM.items() for m in ms for pr in ("linear", "knn")}
    tm = []
    for lv in tags:
        for t in tags[lv]:
            obs = pd.read_csv(EMB_YA / t / "obs.csv", index_col=0)
            for f in [x for x in FAM if FAM[x][2] == EMB_YA]:
                il, ari = bc.ilisi_ari(np.load(EMB_YA / t / f"{FAM[f][0][0]}_f0.npy"), obs)
                tm.append(dict(level=lv, subsample=t, family=f, iLISI=il, kmeans_ari_robust=ari))
        bc.log("mixing", lv)
    a15 = pd.read_csv(config.TABLE_DIR / "blood_conf_tradeoff_runs.csv")
    a15 = a15[a15.family.isin(["No integration (PCA)", "Harmony", "scVI"])]
    tm = pd.concat([pd.DataFrame(tm), a15[["level", "subsample", "family", "iLISI", "kmeans_ari_robust"]]])
    tm.to_csv(config.TABLE_DIR / "p2_young_anchor_tradeoff_runs.csv", index=False)
    agg = tm.groupby(["level", "family"])[["iLISI", "kmeans_ari_robust"]].mean()
    rng = np.random.default_rng(22)
    rows, boot = [], {}
    for lv, lt in tags.items():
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
            for f, (ms, k, _, _) in FAM.items():
                for pr in ("linear", "knn"):
                    boot[(lv, sex, f, pr)] = B[(f, pr)]
                    rows.append(dict(level=lv, sex=sex, probe=pr, family=f, n_draws=len(lt),
                                     auc=np.mean([bc.within_auc(S[(t, m, pr)], st[t]) for t in lt for m in ms]),
                                     ci_lo=np.percentile(B[(f, pr)], 2.5), ci_hi=np.percentile(B[(f, pr)], 97.5),
                                     iLISI=agg.loc[(lv, f), "iLISI"], kmeans_ari_robust=agg.loc[(lv, f), "kmeans_ari_robust"]))
            bc.log("bootstrap", lv, sex)
    tab = pd.DataFrame(rows)
    tab.to_csv(config.TABLE_DIR / "p2_young_anchor.csv", index=False)
    au = tab.set_index(["level", "sex", "probe", "family"]).auc
    diffs = []
    for cid, fa, fb, lv, m in COMPARE + SECONDARY:
        for sex in bc.SEXES:
            for pr in ("linear", "knn"):
                d = boot[(lv, sex, fa, pr)] - boot[(lv, sex, fb, pr)]
                a = 0.05 / m
                diffs.append(dict(id=cid, comparison=f"{fa} - {fb}", level=lv, sex=sex, probe=pr,
                                  diff=au[(lv, sex, pr, fa)] - au[(lv, sex, pr, fb)],
                                  ci_lo=np.percentile(d, 2.5), ci_hi=np.percentile(d, 97.5),
                                  bonf_lo=np.percentile(d, 100 * a / 2), bonf_hi=np.percentile(d, 100 * (1 - a / 2))))
    dif = pd.DataFrame(diffs)
    dif.to_csv(config.TABLE_DIR / "p2_young_anchor_diff.csv", index=False)
    lin = dif[(dif.probe == "linear")].set_index(["id", "sex"])
    above = {c: [bool(lin.loc[(c, s), "bonf_lo"] > 0) for s in bc.SEXES] for c in ("A1", "A2", "A3")}
    mixes = bool(agg.loc[("strong", Y), "iLISI"] > agg.loc[("strong", "No integration (PCA)"), "iLISI"])
    both = [a and b for a, b in zip(above["A1"], above["A2"])]
    verdict = ("SUPPORTED" if all(both) and mixes else "PARTLY SUPPORTED (one sex)" if any(both) and mixes
               else "NOT SUPPORTED")
    md = ["# Phase 2 A: young-anchored correction (generated by scripts/p2_young_anchor.py score)", "",
          "Pre-registered 2026-12-22 (docs/p2_young_anchor_preregistration.md).", "",
          f"**Pre-registered verdict: {verdict}.** A1 Bonferroni CI > 0 (women, men): {above['A1']}; "
          f"A2: {above['A2']}; mixes better than PCA at strong: {mixes}. "
          f"Better than scVI (A3, both sexes): {all(above['A3'])}.", "",
          "| ID | Comparison | Level | Sex | Diff | 95 % CI | Bonferroni CI |", "|---|---|---|---|---|---|---|"]
    for r in dif[dif.probe == "linear"].itertuples():
        md.append(f"| {r.id} | {r.comparison} | {r.level} | {r.sex} | {r.diff:+.3f} | [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | "
                  f"[{r.bonf_lo:+.3f}, {r.bonf_hi:+.3f}] |")
    md += ["", "| Level | Sex | Arm | AUC linear [95 % CI] | iLISI | robust ARI |", "|---|---|---|---|---|---|"]
    for r in tab[tab.probe == "linear"].itertuples():
        md.append(f"| {r.level} | {r.sex} | {r.family} | {r.auc:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}] | "
                  f"{r.iLISI:.3f} | {r.kmeans_ari_robust:.3f} |")
    (config.TABLE_DIR / "p2_young_anchor.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["embed", "score"])
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    embed() if args.step == "embed" else score(args.jobs)
