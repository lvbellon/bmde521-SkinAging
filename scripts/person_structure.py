"""Person-structure preservation: does integration keep how PEOPLE differ inside each dataset? (2026-12-08)

Label-free over-correction metric (expert review, idea 4): uses every donor, with or without a known age, and no age
labels at all, so nothing can be memorised. Age is a person-level variable; a method that erases differences between
people inside a dataset also erases age.

| Step | How |
|---|---|
| Groups | dataset x cell type with >= MIN_PEOPLE people of >= MIN_CELLS cells (Gur at PERSON level, src/gur.py) |
| Reference distances | per group: person pseudobulk = mean of log-normalised counts (10,000 per cell, log1p) on the data's genes; centred; PCA (top K components, K <= people - 1); Euclidean distance between people |
| Method distances | per group: person mean of the method's embedding over the same cells; Euclidean distance between people |
| Score | Spearman correlation of the two distance vectors (Mantel-style), per group; summary = mean over Skin Explorer groups (each group equal) and the Gur value |
Caveats: (1) v4 / v4g are trained to keep this structure (src/distill.py) -> circular for them, reported apart.
(2) Differences between people include technical ones (depth, processing day), which are not wanted biology; the
metric rewards keeping them too. (3) Embeddings are scored on the evaluation subset (<= 500 cells per donor).
Output: results/tables/person_structure[_<variant>].csv (summary) and person_structure_groups[_<variant>].csv
Usage: python scripts/person_structure.py
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from scipy.spatial.distance import pdist  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from src import config, gur  # noqa: E402

GUR = "Gur_2022_external"
DATA, EMB = config.GUR_DATA, config.GUR_EMB
SUF = f"_{config.GUR_VARIANT}" if config.GUR_VARIANT else ""
MIN_PEOPLE, MIN_CELLS, K = 4, 10, 10


def main():
    adata = ad.read_h5ad(DATA)
    obs = gur.to_person_level(adata.obs)
    X = sp.csr_matrix(adata.X, dtype=np.float32)
    lib = np.asarray(X.sum(1)).ravel()
    X = sp.diags(1e4 / np.maximum(lib, 1)) @ X
    X.data = np.log1p(X.data)
    X = sp.csr_matrix(X)
    keys = (obs.dataset.astype(str) + "|" + obs.cell_type.astype(str)).values
    person = obs.donor_key.astype(str).values
    groups = []   # (key, cell indices, person codes, people, reference distances)
    for key, idx in pd.Series(np.arange(len(obs))).groupby(keys).groups.items():
        idx = np.asarray(idx)
        vc = pd.Series(person[idx]).value_counts()
        ok = vc.index[vc >= MIN_CELLS]
        if len(ok) < MIN_PEOPLE:
            continue
        idx = idx[np.isin(person[idx], ok)]
        codes, people = pd.factorize(person[idx])
        M = sp.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))))
        M = sp.diags(1.0 / np.bincount(codes)) @ M
        pb = np.asarray((M @ X[idx]).todense())
        pb = pb - pb.mean(0)
        u, s, _ = np.linalg.svd(pb, full_matrices=False)
        k = min(K, len(people) - 1)
        groups.append((key, idx, M, len(people), pdist(u[:, :k] * s[:k])))
    print(f"{len(groups)} groups; Gur in: {any(g[0].startswith(GUR) for g in groups)}", flush=True)

    names = sorted(f.name[:-4] for f in EMB.glob("*.npy") if not f.name.endswith(".obs_names.npy")
                   and "smoke" not in f.name)
    rows, grows = [], []
    for m in names:
        z = pd.DataFrame(np.load(EMB / f"{m}.npy"), index=np.load(EMB / f"{m}.obs_names.npy")).reindex(obs.index)
        if z.isna().any().any():
            print(f"  skip {m}: missing cells", flush=True)
            continue
        z = z.values
        rhos = {}
        for key, idx, M, n, dref in groups:
            rhos[key] = spearmanr(dref, pdist(M @ z[idx])).statistic
            grows.append(dict(method=m, group=key, people=n, rho=rhos[key]))
        se = {k: v for k, v in rhos.items() if not k.startswith(GUR)}
        gk = [k for k in rhos if k.startswith(GUR)]
        rows.append(dict(method=m, n_groups_skin_explorer=len(se), rho_skin_explorer=np.nanmean(list(se.values())),
                         rho_skin_explorer_se=np.nanstd(list(se.values()), ddof=1) / np.sqrt(len(se)),
                         rho_gur=rhos[gk[0]] if gk else np.nan,
                         circular=bool(re.match(r"scvi_age4", m))))
        print(f"  {m}: SE {rows[-1]['rho_skin_explorer']:.3f}  Gur {rows[-1]['rho_gur']:.3f}", flush=True)
    tab = pd.DataFrame(rows)
    tab.to_csv(config.TABLE_DIR / f"person_structure{SUF}.csv", index=False)
    pd.DataFrame(grows).to_csv(config.TABLE_DIR / f"person_structure_groups{SUF}.csv", index=False)


if __name__ == "__main__":
    main()
