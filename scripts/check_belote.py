"""Why is the age AUC of Belote below 0.5 (benchmark v1)? Reuses the benchmark's data and age metric.

| Part | Question | Output (results/tables/) |
|---|---|---|
| A | Is a donor variable (sex, body site, sample type, sequencing depth) tied to age group? | belote_donors.csv |
| B | Which held-out pairs / donors are predicted the wrong way? | belote_pairs.csv |
| C | Is the observed AUC unusual? Exact permutation test: every possible young/old labelling of the donors | belote_permutation.csv |
| D | Does sequencing depth alone predict age group (same metric, 1 feature)? | printed |
| E | Sensitivity: donors with >= 50 cells only; leave-one-donor-out | belote_sensitivity.csv |

Embeddings: reference (Belote alone, 50 PCs; the positive control) and no integration (PCA, 10 dims).
Usage: python scripts/check_belote.py
"""
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from src import baselines, config, metrics  # noqa: E402

DS = "Belote_Torres_NatureCellBiology_2021"
T = config.TABLE_DIR


def group_data(obs, z, ct, min_cells=metrics.MIN_CELLS_PER_DONOR):
    """Cells of one cell type with a usable age label, donors with >= min_cells cells (as in metrics.age_signal)."""
    m = ((obs.dataset.astype(str) == DS) & obs.age_label_ok.astype(bool) & (obs.cell_type.astype(str) == ct)).values
    donors = obs.donor_key.values[m].astype(str)
    keep = pd.Series(donors).map(pd.Series(donors).value_counts()).values >= min_cells
    o = obs[m][keep]
    y = (o.age_group.astype(str).values == "old").astype(int)
    return z[m][keep], y, donors[keep], o


def pair_table(z, y, donors):
    rows = []
    for a in np.unique(donors[y == 0]):
        for b in np.unique(donors[y == 1]):
            tr = ~np.isin(donors, [a, b])
            te = np.isin(donors, [a, b])
            p = metrics._fit_predict(z, y, donors, tr, te, config.SEED)
            d = donors[te]
            rows.append(dict(young=a, old=b, p_old_young_donor=p[d == a].mean(), p_old_old_donor=p[d == b].mean(),
                             correct=p[d == b].mean() > p[d == a].mean()))
    return pd.DataFrame(rows)


def permutation(z, y, donors):
    """All labellings with the same number of young and old donors."""
    ud = np.unique(donors)
    true_old = set(np.unique(donors[y == 1]))
    k = len(true_old)
    rows = []
    for old in itertools.combinations(ud, k):
        yy = np.isin(donors, old).astype(int)
        cell, donor = metrics._group_auc(z, yy, donors, None, "all_donors", config.SEED)
        rows.append(dict(old_donors="|".join(sorted(s.split("|")[1] for s in old)), cell_auc=cell, donor_auc=donor,
                         observed=set(old) == true_old))
    return pd.DataFrame(rows)


def lodo_donor_auc(z, y, donors):
    """Leave one donor out: mean predicted P(old) per held-out donor, then AUC over donors."""
    ud = np.unique(donors)
    p = {}
    for d in ud:
        te = donors == d
        p[d] = metrics._fit_predict(z, y, donors, ~te, te, config.SEED).mean()
    lab = pd.Series(y, index=donors).groupby(level=0).first()
    return roc_auc_score(lab[ud].values, [p[d] for d in ud])


def main():
    adata = ad.read_h5ad(config.PROCESSED_DIR / "combined_hvg.h5ad")
    ev = np.load(baselines.EMB_DIR / "eval_subset.obs_names.npy")
    adata = adata[ev].copy()
    obs = adata.obs
    bel = adata[obs.dataset.astype(str) == DS].copy()
    bel.obs["genes_detected"] = np.asarray((bel.X > 0).sum(axis=1)).ravel()

    # ---------------------------------------------------------------- A. donor table
    o = bel.obs
    d = o.groupby("donor_key", observed=True).agg(
        age=("age_used", "first"), age_group=("age_group", "first"), label_ok=("age_label_ok", "first"),
        sex=("sex", "first"), region=("region_1", "first"), site_condition=("site_condition", "first"),
        technology=("technology", "first"), n_cells=("cell_type", "size"),
        median_counts=("n_counts", "median"), median_genes=("genes_detected", "median"))
    ct = o.groupby(["donor_key", "cell_type"], observed=True).size().unstack(fill_value=0)
    d = d.join(ct[[c for c in ["Keratinocytes", "Melanocytes"] if c in ct]])
    d["suffix"] = [k.split("|")[1].lstrip("FSA0123456789_") for k in d.index]
    d = d.sort_values("age")
    d.index = [k.split("|")[1] for k in d.index]
    d.to_csv(T / "belote_donors.csv")
    print("A. Donors\n", d.to_string(), "\n")
    lab = d[d.label_ok.astype(bool) & d.age_group.isin(["young", "old"])]
    for col in ["sex", "region", "site_condition", "suffix"]:
        print(pd.crosstab(lab[col], lab.age_group), "\n")
    print("median counts / genes by age group\n", lab.groupby("age_group")[["median_counts", "median_genes"]].median(), "\n")

    # ---------------------------------------------------------------- embeddings
    ref = metrics.reference_embeddings(adata, [DS], n_pcs=50)[DS]
    pca_z, pca_names = baselines.load_embedding("unintegrated_pca_d10")
    pca = pd.DataFrame(pca_z, index=pca_names).reindex(obs.index).values
    embs = {"reference_d50": (obs.loc[ref[1]], ref[0]), "unintegrated_pca_d10": (obs, pca)}

    pairs, perms, sens = [], [], []
    for name, (oo, z) in embs.items():
        for ct_name in ["Keratinocytes", "Melanocytes"]:
            zz, y, donors, og = group_data(oo, z, ct_name)
            # B
            pt = pair_table(zz, y, donors).assign(embedding=name, cell_type=ct_name)
            pairs.append(pt)
            # C
            pm = permutation(zz, y, donors).assign(embedding=name, cell_type=ct_name)
            perms.append(pm)
            obs_row = pm[pm.observed].iloc[0]
            for v in ["cell_auc", "donor_auc"]:
                print(f"C. {name:22s} {ct_name:13s} {v}: observed {obs_row[v]:.3f}; "
                      f"permutations mean {pm[v].mean():.3f}, "
                      f"fraction <= observed {(pm[v] <= obs_row[v] + 1e-12).mean():.3f} (n = {len(pm)})")
            # E
            z50, y50, d50, _ = group_data(oo, z, ct_name, min_cells=50)
            c50, dn50 = metrics._group_auc(z50, y50, d50, None, "all_donors", config.SEED)
            sens.append(dict(embedding=name, cell_type=ct_name, version="main (>= 10 cells per donor)",
                             n_donors=len(np.unique(donors)), cell_auc=obs_row.cell_auc, donor_auc=obs_row.donor_auc))
            sens.append(dict(embedding=name, cell_type=ct_name, version=">= 50 cells per donor",
                             n_donors=len(np.unique(d50)), cell_auc=c50, donor_auc=dn50))
            sens.append(dict(embedding=name, cell_type=ct_name, version="leave one donor out",
                             n_donors=len(np.unique(donors)), cell_auc=np.nan, donor_auc=lodo_donor_auc(zz, y, donors)))
            # D: depth only
            if name == "reference_d50":
                depth = np.log1p(og.n_counts.values.astype(float))[:, None]
                cd, dd = metrics._group_auc(depth, y, donors, None, "all_donors", config.SEED)
                print(f"D. depth only, {ct_name}: cell AUC {cd:.3f}, donor AUC {dd:.3f}")
    pairs = pd.concat(pairs, ignore_index=True)
    pairs.to_csv(T / "belote_pairs.csv", index=False)
    pd.concat(perms, ignore_index=True).to_csv(T / "belote_permutation.csv", index=False)
    sens = pd.DataFrame(sens)
    sens.to_csv(T / "belote_sensitivity.csv", index=False)

    print("\nB. Wrong-way predictions per donor (share of its held-out pairs predicted wrong)")
    for (e, c), g in pairs.groupby(["embedding", "cell_type"]):
        wrong = pd.concat([g.assign(donor=g.young), g.assign(donor=g.old)]).groupby("donor").correct.apply(lambda s: 1 - s.mean())
        wrong.index = [k.split("|")[1] for k in wrong.index]
        print(e, c, wrong.round(2).to_dict())
    print("\nE. Sensitivity\n", sens.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
