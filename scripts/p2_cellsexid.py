"""Phase 2 S: CellSexID sex calls (docs/p2_cellsexid_preregistration.md, written before this ran). 2026-12-15.

Runs in ~/.venvs/dinglab_tools (needs DYLD_FALLBACK_LIBRARY_PATH to xgboost/lib for libomp).
Output: results/tables/p2_sex_calls.csv (one row per person: source, step, recorded sex, male share, call, agrees)
and p2_sex_summary.csv. Usage: python scripts/p2_cellsexid.py
"""
import glob
import sys
import tempfile
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

RAW = Path.home() / "bmde521_data" / "raw" / "h5ad formatted datasets"
SSP = Path.home() / "bmde521_data" / "semiprofiler"
OUT = Path(__file__).resolve().parents[1] / "results" / "tables"
MARKERS = ["XIST", "DDX3Y", "KDM5D", "RPS4Y1", "EIF1AY", "USP9Y", "UTY", "ZFY", "SRY", "TMSB4Y", "NLGN4Y"]
PER_DONOR = 200


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def small(X, genes, obs):
    """Normalise on all genes (10,000 counts, log1p), then keep the 11 markers (absent ones = 0)."""
    a = ad.AnnData(sp.csr_matrix(X, dtype=np.float32), obs=obs)
    a.var_names = pd.Index(genes).astype(str)
    a = a[:, ~a.var_names.duplicated()].copy()
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    M = np.zeros((a.n_obs, len(MARKERS)), dtype=np.float32)
    for j, g in enumerate(MARKERS):
        if g in a.var_names:
            M[:, j] = np.asarray(a[:, g].X.todense()).ravel()
    return ad.AnnData(M, obs=a.obs.copy(), var=pd.DataFrame(index=MARKERS))


def load_skin_explorer():
    rng = np.random.default_rng(0)
    parts = []
    for f in sorted(glob.glob(str(RAW / "adata_*.h5ad"))):
        a = ad.read_h5ad(f)
        ds = a.obs["Study ID"].astype(str).iloc[0] if "Study ID" in a.obs else Path(f).stem
        o = pd.DataFrame({"dataset": a.obs.get("dataset", pd.Series(ds, index=a.obs_names)).astype(str).values,
                          "donor": a.obs["Donor ID"].astype(str).values,
                          "sex": a.obs["Sex"].astype(str).str.lower().values}, index=a.obs_names)
        idx = np.concatenate([rng.permutation(ix)[:PER_DONOR] for ix in o.groupby("donor").indices.values()])
        X = a.X if a.raw is None else a.raw.X
        parts.append(small(X[np.sort(idx)], a.var_names, o.iloc[np.sort(idx)]))
        log(Path(f).name, o.dataset.iloc[0][:40], a.shape, "donors", o.donor.nunique())
    s = ad.concat(parts)
    s.obs["person"] = s.obs.dataset + "|" + s.obs.donor
    return s


def load_gur():
    z = np.load(SSP / "gur_counts.npz")
    X = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    genes = pd.read_csv(SSP / "gur_genes.csv").iloc[:, -1].astype(str).values
    obs = pd.read_csv(SSP / "gur_obs.csv", index_col=0)
    if X.shape[1] != len(genes):
        X = X.T.tocsr()
    o = pd.DataFrame({"dataset": "Gur_2022_external", "donor": obs.person.astype(str).values,
                      "sex": obs.sex.astype(str).str.lower().values, "age_group": obs.age_group.values},
                     index=obs.index)
    g = small(X, genes, o)
    g.obs["person"] = "Gur|" + g.obs.donor
    log("Gur", g.shape, "people", g.obs.person.nunique(), "markers present",
        [m for m in MARKERS if m in set(genes)])
    return g


def fit_predict(train, test):
    from cellsexid import SexPredictionTool
    with tempfile.TemporaryDirectory() as d:
        tr, te = Path(d) / "tr.h5ad", Path(d) / "te.h5ad"
        t = train.copy()
        t.obs["sex"] = t.obs.sex.map({"male": "Male", "female": "Female"})
        t.write_h5ad(tr)
        test.write_h5ad(te)
        tool = SexPredictionTool(species="human", use_predefined_genes=True)
        tool.fit(train_data=str(tr))
        pred, names = tool.predict(test_data=str(te))
    p = pd.Series(np.asarray(pred), index=np.asarray(names).astype(str))
    return p.reindex(test.obs_names.astype(str))


def is_male(p):
    s = p.astype(str).str.lower()
    return s.isin(["1", "male", "m", "1.0"]).astype(float)


def person_calls(test, pred, step):
    d = test.obs.assign(male=is_male(pred).values)
    g = d.groupby("person").agg(dataset=("dataset", "first"), recorded=("sex", "first"), male_share=("male", "mean"),
                                n_cells=("male", "size"))
    if "age_group" in d:
        g["age_group"] = d.groupby("person").age_group.first()
    g["call"] = np.where(g.male_share >= .8, "male", np.where(g.male_share <= .2, "female", "uncertain"))
    g["agrees"] = np.where(g.call == "uncertain", np.nan,
                           np.where(g.recorded.isin(["male", "female"]), (g.call == g.recorded).astype(float), np.nan))
    g["step"] = step
    return g.reset_index()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    se = load_skin_explorer()
    known = se.obs.sex.isin(["male", "female"]).values
    log("Skin Explorer cells", se.n_obs, "known-sex people", se.obs.person[known].nunique(),
        "unknown", se.obs.person[~known].nunique())
    rows = []
    for ds in sorted(se.obs.dataset[known].unique()):                          # Q2: leave one dataset out
        te = se[known & (se.obs.dataset == ds).values]
        tr = se[known & (se.obs.dataset != ds).values]
        rows.append(person_calls(te, fit_predict(tr, te), "Q2 leave-dataset-out"))
        log("Q2", ds[:40], "agree", rows[-1].agrees.mean().round(3))
    tr = se[known]
    if (~known).any():                                                          # Q3: fill unknown
        te = se[~known]
        rows.append(person_calls(te, fit_predict(tr, te), "Q3 fill"))
    gur = load_gur()                                                            # Q1: Gur
    rows.append(person_calls(gur, fit_predict(tr, gur), "Q1 Gur"))
    calls = pd.concat(rows, ignore_index=True)
    calls.to_csv(OUT / "p2_sex_calls.csv", index=False)
    summ = calls.groupby("step").agg(people=("person", "size"), called=("call", lambda c: (c != "uncertain").sum()),
                                     agreement=("agrees", "mean"),
                                     disagreements=("agrees", lambda a: int((a == 0).sum())))
    summ.to_csv(OUT / "p2_sex_summary.csv")
    log("\n" + summ.to_string())
    log("\nDisagreements / uncertain:\n" + calls[(calls.agrees == 0) | (calls.call == "uncertain")]
        .round(2).to_string())
    g = calls[calls.step == "Q1 Gur"]
    log("\nGur old people:\n" + g[g.get("age_group") == "old"].round(2).to_string())
    log("\nQ3 fill:\n" + calls[calls.step == "Q3 fill"].round(2).to_string())


if __name__ == "__main__":
    sys.exit(main())
