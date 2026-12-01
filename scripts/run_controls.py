"""Negative controls for the age metric (code_agent_handoff.md, section 7b).

| Part | Control | Question | Output (results/tables/) |
|---|---|---|---|
| 1 | Fake age signal (same-age split) | Donors of ONE age group, split at random into two fake groups: is there "age" signal? Must be ~0.5 | controls_fake_age.csv |
| 2a | Dissociation stress vs age | Do young and old donors differ in stress score (a technical effect)? | controls_stress_donors.csv |
| 2b | Stress vs each method's age direction | Inside each held-out donor, does the predicted P(old) follow the stress score? | controls_stress_alignment.csv |
| 2c | Stress genes among age genes | Are stress genes ranked high among the real age effects (pseudobulk)? | controls_stress_genes.csv |

Part 1 uses every dataset with >= 4 donors in one age group (young or old), also Ji (all old; age labels are masked in
the main analysis because the skin is tumour-adjacent, but a split among its donors needs no age label).
Baselines never see age labels, so for them part 1 checks the metric; it is reused for scVI-Age (which does).
Usage: python scripts/run_controls.py [--n-splits 30]
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402
from scipy.stats import mannwhitneyu, spearmanr  # noqa: E402

from src import baselines, config, metrics  # noqa: E402

METHODS = ["unintegrated_pca_d10", "harmony_d10", "scvi", "sccobra", "cellanova_d10"]
# Immediate-early / heat-shock genes induced by tissue dissociation (van den Brink et al. 2017, Nat Methods);
# only those among our 3,000 HVG are used.
STRESS_GENES = ["FOS", "FOSB", "JUN", "JUNB", "JUND", "EGR1", "ATF3", "IER2", "IER3", "DUSP1", "HSPA1A", "HSPA1B",
                "HSPA8", "HSPB1", "HSP90AA1", "DNAJB1", "ZFP36", "NR4A1", "KLF2", "KLF4", "KLF6", "CCN1", "SOCS3",
                "PPP1R15A", "BTG2", "MYC", "GADD45B", "CEBPD", "IER5"]
T = config.TABLE_DIR
MIN_SAME_AGE = 4


def fake_age_control(obs, embs, n_splits, rng):
    d = obs[obs.age_group.astype(str).isin(["young", "old"])].drop_duplicates("donor_key")
    cnt = d.groupby(["dataset", "age_group"], observed=True).size()
    rows = []
    for (ds, grp), n in cnt[cnt >= MIN_SAME_AGE].items():
        donors_all = sorted(d[(d.dataset == ds) & (d.age_group == grp)].donor_key.astype(str))
        k = len(donors_all) // 2
        splits = [s for s in itertools.combinations(donors_all, k) if donors_all[0] not in s]   # each split once
        if len(donors_all) % 2:   # odd: both sides allowed to be the smaller group
            splits = list(itertools.combinations(donors_all, k))
        splits = [splits[i] for i in rng.choice(len(splits), min(n_splits, len(splits)), replace=False)]
        in_grp = (obs.dataset.values == ds) & obs.donor_key.astype(str).isin(donors_all).values
        for ct in obs.cell_type[in_grp].astype(str).unique():
            if ct in metrics.DROP_LABELS:
                continue
            m = in_grp & (obs.cell_type.astype(str).values == ct)
            donors = obs.donor_key.values[m].astype(str)
            keep = pd.Series(donors).map(pd.Series(donors).value_counts()).values >= metrics.MIN_CELLS_PER_DONOR
            donors = donors[keep]
            if len(np.unique(donors)) < 2 * metrics.MIN_DONORS_PER_GROUP:
                continue
            for name, z in embs.items():
                zz = z[m][keep]
                for i, s in enumerate(splits):
                    y = np.isin(donors, s).astype(int)
                    if min(len(np.unique(donors[y == 1])), len(np.unique(donors[y == 0]))) < metrics.MIN_DONORS_PER_GROUP:
                        continue
                    cell, donor = metrics._group_auc(zz, y, donors, None, "all_donors", config.SEED)
                    rows.append(dict(dataset=ds, age_group=grp, cell_type=ct, method=name, split=i,
                                     n_donors=len(np.unique(donors)), cell_auc=cell, donor_auc=donor))
        print("fake age:", ds.split("_")[0], grp, len(donors_all), "donors,", len(splits), "splits", flush=True)
    return pd.DataFrame(rows)


def stress_alignment(obs, embs, groups, stress):
    """Held-out pairs as in the age metric; inside each held-out donor, Spearman(P(old), stress score)."""
    rows = []
    for name, z in embs.items():
        for _, g in groups.iterrows():
            m = ((obs.dataset.values == g.dataset) & obs.age_label_ok.astype(bool).values
                 & (obs.cell_type.astype(str).values == g.cell_type))
            donors = obs.donor_key.values[m].astype(str)
            keep = pd.Series(donors).map(pd.Series(donors).value_counts()).values >= metrics.MIN_CELLS_PER_DONOR
            zz, donors, st = z[m][keep], donors[keep], stress[m][keep]
            y = (obs.age_group.values[m][keep].astype(str) == "old").astype(int)
            rs = []
            for a in np.unique(donors[y == 0]):
                for b in np.unique(donors[y == 1]):
                    te = np.isin(donors, [a, b])
                    p = metrics._fit_predict(zz, y, donors, ~te, te, config.SEED)
                    for dn in (a, b):
                        k = donors[te] == dn
                        if k.sum() >= 10:
                            rs.append(spearmanr(p[k], st[te][k]).statistic)
            rows.append(dict(method=name, dataset=g.dataset, cell_type=g.cell_type, rho_within_donor=np.nanmean(rs)))
    return pd.DataFrame(rows)


def stress_genes(adata, ln, wide, genes):
    """Pseudobulk (donor x cell type) in wide-age datasets; per gene, OLS t of old vs young with one fixed effect per
    (dataset, cell type). Rank of stress genes among all genes by |t|."""
    o = adata.obs
    m = o.dataset.isin(wide).values & o.age_label_ok.astype(bool).values
    key = (o.dataset.astype(str) + "|" + o.cell_type.astype(str) + "|" + o.donor_key.astype(str)).values[m]
    pb = pd.DataFrame(ln[m].toarray() if hasattr(ln, "toarray") else ln[m], columns=adata.var_names).groupby(key).mean()
    n = pd.Series(key).value_counts()
    pb = pb.loc[n[n >= 10].index.intersection(pb.index)]
    info = pd.DataFrame([k.split("|", 2) for k in pb.index], columns=["dataset", "cell_type", "donor_key"], index=pb.index)
    age = o.drop_duplicates("donor_key").set_index("donor_key").age_group.astype(str)
    info["old"] = (info.donor_key.map(age) == "old").astype(float)
    block = info.dataset + "|" + info.cell_type
    ok = info.groupby(block).old.transform(lambda s: 0 < s.mean() < 1)   # blocks with both groups
    pb, info, block = pb[ok.values], info[ok.values], block[ok.values]
    X = np.column_stack([info.old.values, pd.get_dummies(block).values.astype(float)])
    Y = pb.values
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    res = Y - X @ beta
    dof = X.shape[0] - np.linalg.matrix_rank(X)
    se = np.sqrt((res ** 2).sum(0) / dof * np.linalg.pinv(X.T @ X)[0, 0])
    t = pd.Series(beta[0] / np.where(se > 0, se, np.nan), index=pb.columns)
    rank = t.abs().rank(pct=True)
    is_stress = t.index.isin(genes)
    p = mannwhitneyu(t.abs()[is_stress].dropna(), t.abs()[~is_stress].dropna(), alternative="greater").pvalue
    tab = pd.DataFrame({"gene": t.index, "t_old_vs_young": t.values, "abs_t_percentile": rank.values,
                        "stress_gene": is_stress}).sort_values("abs_t_percentile", ascending=False)
    return tab, p, len(info)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-splits", type=int, default=30)
    ap.add_argument("--parts", nargs="*", default=["1", "2a", "2b", "2c"], choices=["1", "2a", "2b", "2c"])
    args = ap.parse_args()
    rng = np.random.default_rng(config.SEED)
    adata = ad.read_h5ad(config.PROCESSED_DIR / "combined_hvg.h5ad")
    adata = adata[np.load(baselines.EMB_DIR / "eval_subset.obs_names.npy")].copy()
    obs = adata.obs
    wide = json.loads((config.PROCESSED_DIR / "donor_splits.json").read_text())["leave_one_dataset_out"]
    embs = {}
    for mth in METHODS:
        z, names = baselines.load_embedding(mth)
        embs[mth] = pd.DataFrame(z, index=names).reindex(obs.index).values

    # 1. fake age signal
    if "1" in args.parts:
        fake = fake_age_control(obs, embs, args.n_splits, rng)
        fake.to_csv(T / "controls_fake_age.csv", index=False)
        summ = fake.groupby(["method", "dataset"]).cell_auc.agg(["mean", "std", "count"])
        print("\n1. Fake age (same-age split), cell AUC\n", summ.round(3).to_string())

    # 2. dissociation stress score (log-normalized expression)
    ln = ad.AnnData(adata.X.copy(), obs=obs[[]].copy(), var=adata.var[[]].copy())
    sc.pp.normalize_total(ln, target_sum=1e4)
    sc.pp.log1p(ln)
    genes = [g for g in STRESS_GENES if g in ln.var_names]
    sc.tl.score_genes(ln, genes, random_state=config.SEED)
    stress = ln.obs["score"].values
    print("\nstress genes used:", genes)

    # 2a. donor-level stress vs age (wide-age datasets, all adult donors)
    o = obs.assign(stress=stress)
    o = o[o.dataset.isin(wide) & (o.age_used.astype(float) >= config.ADULT_MIN)]
    dn = o.groupby(["dataset", "donor_key"], observed=True).agg(age=("age_used", "first"), age_group=("age_group", "first"),
                                                                 stress=("stress", "mean")).reset_index()
    if "2a" in args.parts:
        dn.to_csv(T / "controls_stress_donors.csv", index=False)
    rows = []
    for ds, g in dn.groupby("dataset"):
        r = spearmanr(g.age.astype(float), g.stress)
        rows.append(dict(dataset=ds.split("_")[0], n_donors=len(g), spearman_age_stress=r.statistic, p=r.pvalue,
                         stress_young=g[g.age_group == "young"].stress.mean(), stress_old=g[g.age_group == "old"].stress.mean()))
    print("\n2a. Stress vs age (donors)\n", pd.DataFrame(rows).round(3).to_string(index=False))
    by_ds = obs.assign(stress=stress).groupby("dataset", observed=True).stress.mean()
    print("stress score range over all 25 datasets:", round(by_ds.min(), 3), "to", round(by_ds.max(), 3))

    # 2b. alignment of each method's age direction with stress
    groups = metrics.eligible_groups(obs, wide)
    if "2b" in args.parts:
        al = stress_alignment(obs, embs, groups, stress)
        al.to_csv(T / "controls_stress_alignment.csv", index=False)
        print("\n2b. Spearman(P(old), stress) inside held-out donors\n",
              al.pivot_table(index="method", columns="dataset", values="rho_within_donor").rename(
                  columns=lambda c: c.split("_")[0]).round(3).to_string())

    # 2c. stress genes among real age effects
    if "2c" not in args.parts:
        return
    tab, p, n_pb = stress_genes(adata, ln.X, wide, genes)
    tab.to_csv(T / "controls_stress_genes.csv", index=False)
    s = tab[tab.stress_gene]
    print(f"\n2c. {n_pb} pseudobulk samples; stress genes |t| percentile (median {s.abs_t_percentile.median():.2f}); "
          f"Mann-Whitney p (stress genes higher) = {p:.3f}")
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
