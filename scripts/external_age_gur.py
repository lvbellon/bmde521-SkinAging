"""External single-cell age prior, feasibility: Gur et al. 2022 fibroblasts (91 healthy donors, ages 28-75, one study,
MARS-seq), from the human dermal fibroblast atlas (Steele et al.; CELLxGENE dataset e0df3c48). Not in our 25 datasets.

| Step | Question | Output (results/tables/) |
|---|---|---|
| G | Inside Gur: age effect per gene (donor pseudobulk, ~ age + sex); age prediction on held-out donors | external_gur_gene_effects.csv |
| T1 | Do Gur's fibroblast age effects agree with fibroblast age effects in our datasets? Null: ages permuted inside each dataset | external_gur_transfer_genes.csv |
| T2 | Does a Gur signature (top up minus top down genes) order our donors by age (fibroblasts)? Pooled permutation p | external_gur_transfer_donors.csv |

Our side: fibroblast pseudobulk per donor, continuous age, one fixed effect per dataset. Two dataset sets:
"wide-age" (the 4 wide-age datasets) and "all with age" (every dataset with >= 4 adult donors with age and >= 10
fibroblasts each; Ji and Boothby excluded as in the main analysis). Only our 3,000 HVG are used.
Usage: python scripts/external_age_gur.py [--n-perm 500] [--n-sig 50]
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402
from sklearn.linear_model import RidgeCV  # noqa: E402
from sklearn.model_selection import KFold, cross_val_predict  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from src import baselines, config, metrics  # noqa: E402

spec = importlib.util.spec_from_file_location("ext", Path(__file__).with_name("external_age_feasibility.py"))
ext = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ext)

ATLAS = Path.home() / "bmde521_data" / "external" / "steele" / "human_dermal_fibroblast_atlas.h5ad"
T = config.TABLE_DIR
CT = "Fibroblasts"


def gur_pseudobulk(hvg):
    a = ad.read_h5ad(ATLAS)
    o = a.obs
    age = pd.to_numeric(o.development_stage.astype(str).str.extract(r"(\d+)-year")[0], errors="coerce")
    m = ((o.Author.astype(str) == "Gur_2022") & (o.disease.astype(str) == "normal") & age.notna()).values
    raw = a.raw.to_adata()[m]
    name_map = a.var["feature_name"].astype(str) if "feature_name" in a.var else pd.Series(dtype=str)
    sym = (raw.var["feature_name"].astype(str).values if "feature_name" in raw.var
           else pd.Series(raw.var_names).map(name_map).fillna(pd.Series(raw.var_names)).values)
    donors = ("Gur-22-" + o["Donor identifier"].astype(str)).values[m]   # PERSON (53), not sample (91); fixed 2026-12-05
    X = raw.X.tocsr() if hasattr(raw.X, "tocsr") else raw.X
    counts = pd.DataFrame.sparse.from_spmatrix(X, columns=sym).sparse.to_dense().groupby(donors).sum()
    counts = counts.T.groupby(level=0).sum().T                     # duplicate symbols summed
    logcpm = np.log1p(counts.div(counts.sum(1), axis=0) * 1e6)    # log CPM on all genes, then our HVG
    info = (pd.DataFrame({"donor": donors, "age": age.values[m], "sex": o.sex.astype(str).values[m]})
            .drop_duplicates("donor").set_index("donor").loc[logcpm.index])
    info["n_cells"] = pd.Series(donors).value_counts().reindex(logcpm.index).values
    return logcpm.reindex(columns=hvg).dropna(axis=1), info


def gur_effects(pb, info):
    Xc = np.column_stack([np.ones(len(info)), info.age, info.sex == "female"]).astype(float)
    t = pd.Series(ext.ols_t(pb.values, Xc, col=1), index=pb.columns)
    model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 5, 11)))
    p = cross_val_predict(model, pb.values, info.age.values, cv=KFold(5, shuffle=True, random_state=config.SEED))
    return t, dict(n_donors=len(info), pearson_r=pearsonr(p, info.age).statistic,
                   median_abs_error=float(np.median(np.abs(p - info.age))))


def our_fibroblast_pseudobulk(adata, datasets):
    o = adata.obs
    m = (o.dataset.isin(datasets) & (o.age_used.astype(float) >= config.ADULT_MIN)
         & (o.cell_type.astype(str) == CT)).values
    ln = ad.AnnData(adata.X[m].copy(), var=adata.var[[]].copy())
    sc.pp.normalize_total(ln, target_sum=1e4)
    sc.pp.log1p(ln)
    key = (o.dataset.astype(str) + "|" + CT + "|" + o.donor_key.astype(str)).values[m]
    n = pd.Series(key).value_counts()
    pb = pd.DataFrame(ln.X.toarray(), columns=adata.var_names).groupby(key).mean()
    pb = pb.loc[n[n >= metrics.MIN_CELLS_PER_DONOR].index.intersection(pb.index)]
    info = pd.DataFrame([k.split("|", 2) for k in pb.index], columns=["dataset", "cell_type", "donor_key"], index=pb.index)
    age = o.drop_duplicates("donor_key").set_index("donor_key").age_used.astype(float)
    info["age"] = info.donor_key.map(age).values
    info["block"] = info.dataset + "|" + info.cell_type
    keep = info.block.map(info.groupby("block").donor_key.nunique()).values >= 4
    keep &= info.block.map(info.groupby("block").age.nunique()).values >= 3   # some age spread
    return pb[keep], info[keep]


def transfer(pb, info, g_t, n_perm, n_sig, rng, label):
    genes = g_t.index.intersection(pb.columns)
    g = g_t[genes]
    obs_t = ext.our_age_t(pb[genes], info, info.age.values)
    rho = spearmanr(g, obs_t, nan_policy="omit").statistic
    null = np.array([spearmanr(g, ext.our_age_t(pb[genes], info, ext.permute_ages(info, rng)), nan_policy="omit").statistic
                     for _ in range(n_perm)])
    p1 = ((null >= rho).sum() + 1) / (n_perm + 1)
    up = list(g.sort_values(ascending=False).index[:n_sig])
    down = list(g.sort_values().index[:n_sig])
    obs_sig = ext.signature_spearman(pb, info, info.age.values, up, down)
    nulls = {ds: [] for ds in obs_sig}
    for _ in range(n_perm):
        for ds, v in ext.signature_spearman(pb, info, ext.permute_ages(info, rng), up, down).items():
            nulls[ds].append(v)
    per_ds = pd.DataFrame([dict(datasets=label, dataset=ds.split("_")[0], n_donors=info[info.dataset == ds].donor_key.nunique(),
                                spearman=obs_sig[ds], null_mean=np.mean(nulls[ds]),
                                p=((np.array(nulls[ds]) >= obs_sig[ds]).sum() + 1) / (n_perm + 1)) for ds in obs_sig])
    pooled = metrics.pooled_permutation_p({k: np.array(v) for k, v in nulls.items()}, obs_sig)
    summary = dict(datasets=label, n_datasets=info.dataset.nunique(), n_donors=info.donor_key.nunique(),
                   t1_spearman=rho, t1_null_mean=null.mean(), t1_p=p1,
                   t2_mean_spearman=np.mean(list(obs_sig.values())), t2_pooled_p=pooled)
    return summary, per_ds, pd.DataFrame({"gur_t": g, "our_t": obs_t}), up, down


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=500)
    ap.add_argument("--n-sig", type=int, default=50)
    args = ap.parse_args()
    rng = np.random.default_rng(config.SEED)
    adata = ad.read_h5ad(config.PROCESSED_DIR / "combined_hvg.h5ad")
    adata = adata[np.load(baselines.EMB_DIR / "eval_subset.obs_names.npy")].copy()
    wide = json.loads((config.PROCESSED_DIR / "donor_splits.json").read_text())["leave_one_dataset_out"]
    all_ds = sorted(set(adata.obs.dataset.astype(str)) - set(config.AGE_LABEL_EXCLUDED_DATASETS))

    # G. inside Gur
    gpb, ginfo = gur_pseudobulk(adata.var_names)
    g_t, gpred = gur_effects(gpb, ginfo)
    g_t.rename("t_age").to_csv(T / "external_gur_gene_effects.csv")
    print(f"G. Gur: {len(ginfo)} donors (ages {ginfo.age.min():.0f}-{ginfo.age.max():.0f}; median "
          f"{ginfo.n_cells.median():.0f} fibroblasts per donor), {gpb.shape[1]} of {adata.n_vars} HVG")
    print("G. age prediction on held-out Gur donors:", {k: round(v, 3) for k, v in gpred.items()})
    print("G. genes with |t| > 4:", int((g_t.abs() > 4).sum()), "| top up:", list(g_t.sort_values(ascending=False).index[:12]),
          "| top down:", list(g_t.sort_values().index[:12]))

    # T1 + T2 on two dataset sets
    sums, per = [], []
    for label, dss in [("wide-age (4)", wide), ("all with age", all_ds)]:
        pb, info = our_fibroblast_pseudobulk(adata, dss)
        s, p, genes_tab, up, down = transfer(pb, info, g_t, args.n_perm, args.n_sig, rng, label)
        sums.append(s)
        per.append(p)
        genes_tab.to_csv(T / f"external_gur_transfer_genes_{'wide' if 'wide' in label else 'all'}.csv")
    sums = pd.DataFrame(sums)
    per = pd.concat(per, ignore_index=True)
    sums.to_csv(T / "external_gur_transfer_summary.csv", index=False)
    per.to_csv(T / "external_gur_transfer_donors.csv", index=False)
    pd.set_option("display.width", 220)
    print("\nT1/T2 summary\n", sums.round(4).to_string(index=False))
    print("\nT2 per dataset\n", per.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
