"""Feasibility of an external age prior: does the age signal of GTEx bulk skin transfer to our single-cell data?

| Step | Question | Output (results/tables/) |
|---|---|---|
| G | Age effect per gene in GTEx skin (2 sites, each adjusted for sex, death type, RIN, ischemic time); do the 2 sites agree? Ridge age prediction on held-out GTEx donors | external_gtex_gene_effects.csv |
| T1 | Gene level: do GTEx age effects agree with the age effects inside our wide-age datasets? Null: donor ages permuted inside each dataset | external_transfer_genes.csv |
| T2 | Donor level: does a GTEx age signature (top up minus top down genes) order our donors by age? Pooled permutation p | external_transfer_donors.csv |

GTEx v8 open access (ages in 10-year bins; bin midpoints used), downloaded to <data>/external/gtex/.
Only our 3,000 HVG are used. GTEx is never used in any training here; this only checks transfer.
Usage: python scripts/external_age_feasibility.py [--n-perm 500] [--n-sig 50]
"""
import argparse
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
from sklearn.model_selection import GroupKFold, cross_val_predict  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from src import baselines, config, metrics  # noqa: E402

GTEX = Path.home() / "bmde521_data" / "external" / "gtex"
TISSUES = {"sun-exposed (lower leg)": "gene_reads_2017-06-05_v8_skin_sun_exposed_lower_leg.gct.gz",
           "not sun-exposed (suprapubic)": "gene_reads_2017-06-05_v8_skin_not_sun_exposed_suprapubic.gct.gz"}
T = config.TABLE_DIR


def ols_t(Y, X, col=0):
    """t statistic of column `col` of X for every column of Y (least squares)."""
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    res = Y - X @ beta
    dof = X.shape[0] - np.linalg.matrix_rank(X)
    se = np.sqrt((res ** 2).sum(0) / dof * np.linalg.pinv(X.T @ X)[col, col])
    return beta[col] / np.where(se > 0, se, np.nan)


def load_gtex(hvg):
    subj = pd.read_csv(GTEX / "GTEx_Analysis_v8_Annotations_SubjectPhenotypesDS.txt", sep="\t").set_index("SUBJID")
    attr = pd.read_csv(GTEX / "GTEx_Analysis_v8_Annotations_SampleAttributesDS.txt", sep="\t",
                       usecols=["SAMPID", "SMRIN", "SMTSISCH"], low_memory=False).set_index("SAMPID")
    out = {}
    for name, f in TISSUES.items():
        df = pd.read_csv(GTEX / f, sep="\t", skiprows=2).drop(columns=["id", "Name"], errors="ignore")
        df = df.groupby("Description").sum()                 # gene symbol; duplicates summed
        cpm = np.log1p(df / df.sum(0) * 1e6)                  # log CPM on ALL genes, then keep our HVG
        cpm = cpm.reindex(hvg).dropna()
        s = pd.DataFrame(index=cpm.columns)
        s["subject"] = ["-".join(c.split("-")[:2]) for c in s.index]
        s = s.join(subj, on="subject").join(attr)
        s["age"] = s.AGE.str[:2].astype(float) + 4.5          # bin midpoint (20-29 -> 24.5)
        ok = s[["age", "SEX", "DTHHRDY", "SMRIN", "SMTSISCH"]].notna().all(axis=1)
        out[name] = (cpm.loc[:, ok.values].T, s[ok])
        print(f"GTEx {name}: {ok.sum()} samples, {cpm.shape[0]} of {len(hvg)} HVG", flush=True)
    return out


REF_DROP = ["Unknown", "Erythrocytes"]


def reference_profiles(adata):
    """Mean expression (CPM over our HVG) of each cell type: mean per (dataset, cell type), then mean over datasets,
    so no single dataset dominates. Returns genes x cell types (linear scale)."""
    o = adata.obs
    m = ~o.cell_type.astype(str).isin(REF_DROP).values
    X = adata.X[m]
    lib = np.asarray(X.sum(1)).ravel()
    cpm = X.multiply(1e6 / lib[:, None]).tocsr()
    key = (o.dataset.astype(str) + "|" + o.cell_type.astype(str)).values[m]
    means = pd.DataFrame(cpm.toarray(), columns=adata.var_names).groupby(key).mean()
    ct = [k.split("|")[1] for k in means.index]
    return means.groupby(ct).mean().T


def marker_genes(ref, n=25, min_cpm=10):
    """Top n genes per cell type by log ratio to the highest other cell type."""
    lr = np.log2(ref + 1)
    out = []
    for c in ref.columns:
        score = lr[c] - lr.drop(columns=c).max(axis=1)
        out += list(score[ref[c] >= min_cpm].sort_values(ascending=False).index[:n])
    return list(dict.fromkeys(out))


def deconvolve(gt_cpm_linear, ref, markers):
    """Non-negative least squares of each bulk sample on the reference (marker genes); proportions sum to 1."""
    from scipy.optimize import nnls
    g = [x for x in markers if x in gt_cpm_linear.columns]
    A = ref.loc[g].values
    A = A / A.sum(0)                                      # each cell-type profile scaled to the same total
    props = []
    for _, row in gt_cpm_linear[g].iterrows():
        w, _ = nnls(A, row.values / row.values.sum())
        props.append(w / w.sum() if w.sum() > 0 else w)
    return pd.DataFrame(props, index=gt_cpm_linear.index, columns=ref.columns)


def clr(props, eps=1e-3):
    """Centered log-ratio of proportions (drop one column: they sum to 1)."""
    lp = np.log(props + eps)
    lp = lp.sub(lp.mean(axis=1), axis=0)
    return lp.drop(columns=["Keratinocytes"])


def gtex_effects(gt, props=None):
    rows, preds = {}, []
    for name, (Xg, s) in gt.items():
        cov = np.column_stack([np.ones(len(s)), s.age, s.SEX == 2, s.SMRIN, s.SMTSISCH,
                               pd.get_dummies(s.DTHHRDY.astype(int), drop_first=True).values]).astype(float)
        if props is not None:
            cov = np.column_stack([cov, clr(props[name].loc[Xg.index]).values])
        rows[name] = pd.Series(ols_t(Xg.values, cov, col=1), index=Xg.columns)
        model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 5, 11)))
        p = cross_val_predict(model, Xg.values, s.age.values, groups=s.subject.values, cv=GroupKFold(5))
        preds.append(dict(tissue=name, n=len(s), pearson_r=pearsonr(p, s.age).statistic,
                          median_abs_error=np.median(np.abs(p - s.age))))
    eff = pd.DataFrame(rows)
    eff["t_mean"] = eff.mean(axis=1)
    return eff, pd.DataFrame(preds)


def our_pseudobulk(adata, wide):
    """Donor x cell type pseudobulk (log-normalized), wide-age datasets, adult donors with age, >= 10 cells."""
    o = adata.obs
    m = (o.dataset.isin(wide) & (o.age_used.astype(float) >= config.ADULT_MIN)
         & ~o.cell_type.astype(str).isin(metrics.DROP_LABELS)).values
    ln = ad.AnnData(adata.X[m].copy(), var=adata.var[[]].copy())
    sc.pp.normalize_total(ln, target_sum=1e4)
    sc.pp.log1p(ln)
    key = (o.dataset.astype(str) + "|" + o.cell_type.astype(str) + "|" + o.donor_key.astype(str)).values[m]
    n = pd.Series(key).value_counts()
    pb = pd.DataFrame(ln.X.toarray(), columns=adata.var_names).groupby(key).mean()
    pb = pb.loc[n[n >= metrics.MIN_CELLS_PER_DONOR].index.intersection(pb.index)]
    info = pd.DataFrame([k.split("|", 2) for k in pb.index], columns=["dataset", "cell_type", "donor_key"], index=pb.index)
    age = o.drop_duplicates("donor_key").set_index("donor_key").age_used.astype(float)
    info["age"] = info.donor_key.map(age).values
    info["block"] = info.dataset + "|" + info.cell_type
    nd = info.groupby("block").donor_key.nunique()
    keep = info.block.map(nd).values >= 4                     # >= 4 donors in a (dataset, cell type) block
    return pb[keep], info[keep]


def permute_ages(info, rng):
    """Donor ages permuted inside each dataset (same permutation for all cell types of a donor)."""
    d = info.drop_duplicates("donor_key")[["dataset", "donor_key", "age"]]
    new = {}
    for _, g in d.groupby("dataset"):
        new.update(dict(zip(g.donor_key, rng.permutation(g.age.values))))
    return info.donor_key.map(new).values


def our_age_t(pb, info, age):
    """Per gene, t of continuous age with one fixed effect per (dataset, cell type) block."""
    X = np.column_stack([age, pd.get_dummies(info.block).values.astype(float)])
    return pd.Series(ols_t(pb.values, X, col=0), index=pb.columns)


def signature_spearman(pb, info, age, up, down):
    """Score = mean z(up genes) - mean z(down genes), z inside each block; Spearman with age per block;
    mean over blocks inside each dataset."""
    z = pb.groupby(info.block.values).transform(lambda x: (x - x.mean()) / (x.std() + 1e-9))
    score = z[up].mean(axis=1) - z[down].mean(axis=1)
    out = {}
    for ds, g in info.assign(score=score.values, a=age).groupby("dataset"):
        rs = [spearmanr(b.score, b.a).statistic for _, b in g.groupby("block") if b.a.nunique() > 2]
        out[ds] = np.nanmean(rs)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=500)
    ap.add_argument("--n-sig", type=int, default=50)
    ap.add_argument("--composition", action="store_true",
                    help="adjust GTEx age effects for cell-type proportions (deconvolution with our single-cell data)")
    args = ap.parse_args()
    sfx = "_adjusted" if args.composition else ""
    rng = np.random.default_rng(config.SEED)
    adata = ad.read_h5ad(config.PROCESSED_DIR / "combined_hvg.h5ad")
    adata = adata[np.load(baselines.EMB_DIR / "eval_subset.obs_names.npy")].copy()
    wide = json.loads((config.PROCESSED_DIR / "donor_splits.json").read_text())["leave_one_dataset_out"]

    # G. GTEx alone
    gt = load_gtex(adata.var_names)
    props = None
    if args.composition:
        ref = reference_profiles(adata)
        markers = marker_genes(ref)
        props = {name: deconvolve(np.expm1(Xg), ref, markers) for name, (Xg, s) in gt.items()}
        rows = []
        for name, (Xg, s) in gt.items():
            p = props[name]
            for c in p.columns:
                r = spearmanr(p[c], s.loc[p.index, "age"])
                rows.append(dict(tissue=name, cell_type=c, mean_proportion=p[c].mean(),
                                 spearman_with_age=r.statistic, p=r.pvalue))
            p.assign(age=s.age.values).to_csv(T / f"external_gtex_proportions_{'sun' if 'sun-exposed (' in name else 'nonsun'}.csv")
        comp = pd.DataFrame(rows)
        comp.to_csv(T / "external_gtex_composition_vs_age.csv", index=False)
        print(f"\nDeconvolution: {len(markers)} marker genes, {ref.shape[1]} cell types")
        print(comp.pivot_table(index="cell_type", columns="tissue", values=["mean_proportion", "spearman_with_age"])
              .round(3).to_string())
    eff, pred = gtex_effects(gt, props)
    names = list(TISSUES)
    r_sites = spearmanr(eff[names[0]], eff[names[1]], nan_policy="omit").statistic
    eff.to_csv(T / f"external_gtex_gene_effects{sfx}.csv")
    if args.composition and (T / "external_gtex_gene_effects.csv").exists():
        raw = pd.read_csv(T / "external_gtex_gene_effects.csv", index_col=0).t_mean
        both = pd.DataFrame({"unadjusted": raw, "adjusted": eff.t_mean}).dropna()
        print("G. unadjusted vs adjusted age t: Spearman", round(spearmanr(both.unadjusted, both.adjusted).statistic, 3))
        print(both.loc[[g for g in ["CDKN2A", "CD8A", "GZMB", "CXCL9", "TYR", "MLANA", "PMEL", "COL1A1", "MMP1"]
                        if g in both.index]].round(2).to_string())
    print("\nG. GTEx ridge age prediction (held-out donors)\n", pred.round(3).to_string(index=False))
    print(f"G. agreement of gene age effects between the 2 GTEx skin sites: Spearman {r_sites:.3f}")
    print("G. genes with |t| > 4 (mean of sites):", int((eff.t_mean.abs() > 4).sum()), "of", len(eff))

    # T1. gene-level transfer
    pb, info = our_pseudobulk(adata, wide)
    genes = eff.index.intersection(pb.columns)
    g_t = eff.t_mean[genes]
    obs_t = our_age_t(pb[genes], info, info.age.values)
    rho = spearmanr(g_t, obs_t, nan_policy="omit").statistic
    null = np.array([spearmanr(g_t, our_age_t(pb[genes], info, permute_ages(info, rng)), nan_policy="omit").statistic
                     for _ in range(args.n_perm)])
    p1 = ((null >= rho).sum() + 1) / (len(null) + 1)
    top = g_t.abs().sort_values(ascending=False).index[:200]
    rho_top = spearmanr(g_t[top], obs_t[top], nan_policy="omit").statistic
    pd.DataFrame({"gtex_t": g_t, "our_t": obs_t}).to_csv(T / f"external_transfer_genes{sfx}.csv")
    print(f"\nT1. {len(info)} pseudobulk samples, {info.donor_key.nunique()} donors, {info.block.nunique()} blocks")
    print(f"T1. Spearman(GTEx age t, our age t), {len(genes)} genes: {rho:.3f}; null mean {null.mean():.3f}, "
          f"p = {p1:.4f}; top 200 GTEx genes: {rho_top:.3f}")

    # T2. donor-level transfer: GTEx signature
    up = list(g_t.sort_values(ascending=False).index[:args.n_sig])
    down = list(g_t.sort_values().index[:args.n_sig])
    obs_sig = signature_spearman(pb, info, info.age.values, up, down)
    nulls = {ds: [] for ds in obs_sig}
    for _ in range(args.n_perm):
        for ds, v in signature_spearman(pb, info, permute_ages(info, rng), up, down).items():
            nulls[ds].append(v)
    rows = [dict(dataset=ds.split("_")[0], spearman=obs_sig[ds], null_mean=np.mean(nulls[ds]),
                 p=((np.array(nulls[ds]) >= obs_sig[ds]).sum() + 1) / (args.n_perm + 1)) for ds in obs_sig]
    tab = pd.DataFrame(rows)
    pooled = metrics.pooled_permutation_p({k: np.array(v) for k, v in nulls.items()}, obs_sig)
    tab.to_csv(T / f"external_transfer_donors{sfx}.csv", index=False)
    print(f"\nT2. GTEx signature ({args.n_sig} up, {args.n_sig} down) vs donor age, per dataset\n",
          tab.round(3).to_string(index=False))
    print(f"T2. mean Spearman {np.mean(list(obs_sig.values())):.3f}, pooled p = {pooled:.4f}")
    print("top up:", up[:15], "\ntop down:", down[:15])


if __name__ == "__main__":
    main()
