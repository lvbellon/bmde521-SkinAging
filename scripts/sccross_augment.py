"""Amendment 6, test B (pre-registered 2026-12-09): does scCross augmentation raise the age score?

Step 1, generate (scCross environment):  ~/.venvs/sccross/bin/python scripts/sccross_augment.py generate
    The test A model (~/bmde521_data/sccross/gur/cross.dill, trained once on the 15,393 Gur fibroblasts, age-blind)
    runs generate_augment twice: 2 generated cells per real cell, each labelled with its source person.
    Output: ~/bmde521_data/sccross/gur/augment.npz (counts of real and generated cells, person, generated flag).
Step 2, score (main environment):         ~/.venvs/skin-main/bin/python scripts/sccross_augment.py score
    Space: PCA 50 of log1p(counts / total * 1e4), fitted on REAL cells only; generated cells projected.
    Arms: real; real + generated; copy control (real cells copied 3x, same count as real + generated).
    Frozen women test (17 young vs 7 old; probe trained on all other young / old people, both sexes, each person
    weighted equally, src/metrics). Generated / copied cells enter TRAINING only; the held-out pair is scored on its
    real cells. Linear probe (main) and kNN. Paired differences over 4,000 person bootstraps.
    Claim: augmentation helps only if CI(aug - real) excludes 0 AND aug beats the copy control.
    Output: results/tables/sccross_augment.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

D = Path.home() / "bmde521_data" / "sccross" / "gur"


def generate():
    import os
    import anndata as ad
    import scipy.sparse as sp
    import sccross
    os.chdir(D.parent)  # scCross reads ./gene_sets
    cross = sccross.models.load_model(str(D / "cross.dill"))
    a = ad.read_h5ad(D / "gur_sccross.h5ad")
    X = a.layers["counts"]
    X = X.toarray() if sp.issparse(X) else np.asarray(X)
    parts, person, gen = [X], [a.obs.person.values], [np.zeros(a.n_obs, bool)]
    for rep in range(2):
        import torch
        torch.manual_seed(rep)
        g = cross.generate_augment("rna", a)
        parts.append(np.asarray(g, dtype=np.float32))
        person.append(a.obs.person.values)
        gen.append(np.ones(a.n_obs, bool))
        print("generated", rep + 1, g.shape, "mean counts real / generated:",
              round(float(X.sum(1).mean()), 1), round(float(np.asarray(g).sum(1).mean()), 1), flush=True)
    np.savez_compressed(D / "augment.npz", X=np.vstack(parts).astype(np.float32), person=np.concatenate(person),
                        gen=np.concatenate(gen), genes=np.asarray(a.var_names, dtype=str))


def score():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from sklearn.decomposition import PCA
    from src import config, metrics
    f = np.load(D / "augment.npz", allow_pickle=True)
    X, person, gen = f["X"], f["person"].astype(str), f["gen"]
    obs = pd.read_csv(Path.home() / "bmde521_data" / "semiprofiler" / "gur_obs.csv", index_col=0)
    lab = obs.drop_duplicates("person").set_index("person")
    L = np.log1p(X / np.maximum(X.sum(1, keepdims=True), 1) * 1e4)
    pca = PCA(50, random_state=0).fit(L[~gen])
    Z = pca.transform(L).astype(np.float32)
    grp, sex = lab.age_group.astype(str), lab.sex.astype(str)
    old = np.sort(grp.index[grp == "old"].values)
    young_w = np.sort(grp.index[(grp == "young") & (sex == "female")].values)
    yo = set(grp.index[grp.isin(["young", "old"])])
    real_idx = np.where(~gen)[0]
    arms = {"real": real_idx,
            "real_plus_generated": np.arange(len(person)),
            "copy_control": np.concatenate([real_idx] * 3)}
    mats = {}
    for probe in ("linear", "knn"):
        metrics.set_probe(probe)
        for arm, idx in arms.items():
            idx = idx[np.isin(person[idx], list(yo))]
            z, d, g = Z[idx], person[idx], gen[idx].copy()
            if arm == "copy_control":
                g[len(idx) // 3:] = True        # copies are training-only, like generated cells
            y = np.isin(d, old).astype(int)
            M = np.zeros((len(young_w), len(old)))
            for i, a in enumerate(young_w):
                for j, b in enumerate(old):
                    te = np.isin(d, [a, b]) & ~g
                    tr = ~np.isin(d, [a, b])
                    p = metrics._fit_predict(z, y, d, tr, te, config.SEED)
                    dt = d[te]
                    M[i, j] = float(p[dt == b].mean() > p[dt == a].mean())
            mats[(arm, probe)] = M
            print(probe, arm, "AUC", round(M.mean(), 3), flush=True)
        metrics.set_probe("linear")
    rng = np.random.default_rng(0)
    rows = []
    for probe in ("linear", "knn"):
        draws = {k: [] for k in arms}
        for _ in range(4000):
            yi = rng.integers(0, len(young_w), len(young_w))
            oi = rng.integers(0, len(old), len(old))
            for k in arms:
                draws[k].append(mats[(k, probe)][np.ix_(yi, oi)].mean())
        draws = {k: np.array(v) for k, v in draws.items()}
        for k in arms:
            rows.append(dict(probe=probe, comparison=k, value=mats[(k, probe)].mean(),
                             ci_lo=np.percentile(draws[k], 2.5), ci_hi=np.percentile(draws[k], 97.5)))
        for a_, b_ in (("real_plus_generated", "real"), ("real_plus_generated", "copy_control"),
                       ("copy_control", "real")):
            dd = draws[a_] - draws[b_]
            rows.append(dict(probe=probe, comparison=f"{a_} - {b_}",
                             value=mats[(a_, probe)].mean() - mats[(b_, probe)].mean(),
                             ci_lo=np.percentile(dd, 2.5), ci_hi=np.percentile(dd, 97.5), p_le_0=float((dd <= 0).mean())))
    out = pd.DataFrame(rows)
    lin = out[(out.probe == "linear")].set_index("comparison")
    out["claim_augmentation_helps"] = bool(lin.loc["real_plus_generated - real", "ci_lo"] > 0
                                           and lin.loc["real_plus_generated - copy_control", "ci_lo"] > 0)
    out.to_csv(config.TABLE_DIR / "sccross_augment.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    {"generate": generate, "score": score}[sys.argv[1]]()
