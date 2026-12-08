"""Which genes carry MrVI's per-cell age effect in Gur fibroblasts? (2026-12-05; follows scripts/run_mrvi_gur.py)

Same models and design as the main MrVI result: balanced design (one sample per person, <= 150 cells), covariates
age + sex + log cell count + log median UMI, 3 seeds. For every cell MrVI gives the log fold change (LFC) of each gene
per unit of (standardised) age; we average it per subtype. Gene-level null: the same LFCs with person ages permuted
within sex (`--n-null`, default 100), so every gene and subtype gets its own null mean / sd.

| Step | How |
|---|---|
| Gene age effect | mean LFC per subtype (and all cells); z = (real - null mean) / null sd; two-sided empirical p per seed |
| Combine seeds | mean z; sign agreement over seeds; p_max = largest p over seeds (gene must pass in every seed); BH q on p_max per subtype. Empirical p cannot go below 1 / (n_null + 1), too coarse for 2,500 genes, so also p_norm = two-sided normal p of each seed's z (null mean / sd from the permutations), p_norm_max and q_norm |
| Agreement with Gur pseudobulk | Spearman of mean z (all cells) with the person-level Gur pseudobulk age t (external_gur_gene_effects.csv, age + sex), shared genes; null: the same Spearman for each permuted-age LFC |
| Gene sets | top 100 up and top 100 down genes by mean z (sign consistent) vs GTEx Skin ageing (20-29 vs 60-69 / 70-79, Up and Down), SenMayo, GenAge; hypergeometric within the 2,500 genes; preranked GSEA (gseapy, 1,000 permutations) on mean z: Hallmark, Reactome senescence / SASP, KEGG senescence, SenMayo, GenAge, GTEx Skin |

| Output (results/tables/) | Content |
|---|---|
| mrvi_gur_age_genes.csv | subtype, gene, mean LFC, mean z, sign agreement, p per seed, p_max, q |
| mrvi_gur_age_genes_overlap.csv | subtype, direction, gene set, overlap, expected, odds ratio, p |
| mrvi_gur_age_genes_gsea.csv | subtype, gene set, NES, p, FDR |
| mrvi_gur_age_genes_vs_pseudobulk.csv | seed, Spearman real, null mean / sd, p |

Usage: python scripts/mrvi_gur_genes.py [--seeds 0 1 2] [--n-null 100] [--subtypes all A1 A3 B2 B4 T1]
"""
import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hypergeom, norm, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402

_spec = importlib.util.spec_from_file_location("run_mrvi_gur", Path(__file__).with_name("run_mrvi_gur.py"))
mr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mr)
_spec = importlib.util.spec_from_file_location("markers", Path(__file__).with_name("run_markers_pathways.py"))
mk = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mk)

T = config.TABLE_DIR
COVS = ["age_cov", "sex", "log_cells", "log_umi"]
TOP = 100


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def lfc_by_subtype(model, a, age_by_person, mc):
    a.obs["age_cov"] = a.obs.person.map(age_by_person).astype(float).values
    model.update_sample_info(a)
    r = model.differential_expression(a, sample_cov_keys=COVS, delta=None, mc_samples=mc, store_lfc=True,
                                      store_lfc_metadata_subset=["age_cov"])
    lfc = pd.DataFrame(r.lfc.sel(covariate_sub="age_cov").values, index=a.obs_names, columns=r.gene.values)
    per = lfc.groupby(a.obs.subtype.values).mean().T
    per["all cells"] = lfc.mean().values
    return per                                       # genes x subtypes


def bh(p):
    return mr.bh(p)


def run_seed(seed, n_null, mc, gur_t):
    from scvi.external import MRVI
    rng = np.random.default_rng(config.SEED + 100 + seed)
    a = mr.load_design("balanced")
    model = MRVI.load(mr.model_dir("balanced", seed), adata=a)
    people = a.obs.drop_duplicates("person").set_index("person")[["age", "sex"]].astype({"sex": str})
    real = lfc_by_subtype(model, a, people.age, mc)
    nulls = []
    for i in range(n_null):
        nulls.append(lfc_by_subtype(model, a, mr.within_sex_perm(people, rng), mc))
        if (i + 1) % 20 == 0:
            log(f"seed {seed}: null {i + 1}/{n_null}")
    N = np.stack([n.values for n in nulls])          # null x genes x subtypes
    mu, sd = N.mean(0), N.std(0) + 1e-12
    z = (real.values - mu) / sd
    p = (1 + (np.abs(N - mu) >= np.abs(real.values - mu)[None]).sum(0)) / (1 + n_null)
    out = pd.DataFrame({"gene": np.repeat(real.index.values, real.shape[1]),
                        "subtype": np.tile(real.columns.values, real.shape[0]),
                        "lfc": real.values.ravel(), "z": z.ravel(), "p": p.ravel(),
                        "p_norm": 2 * norm.sf(np.abs(z)).ravel()})
    out["seed"] = seed
    # agreement with the Gur pseudobulk age t (all cells)
    shared = gur_t.index.intersection(real.index)
    zs = pd.Series(z[:, list(real.columns).index("all cells")], index=real.index)
    rho = spearmanr(zs[shared], gur_t[shared]).statistic
    rho_null = np.array([spearmanr(pd.Series(n["all cells"].values, index=real.index)[shared] - 0, gur_t[shared])
                         .statistic for n in nulls])
    rho_real_lfc = spearmanr(real["all cells"][shared], gur_t[shared]).statistic
    agree = dict(seed=seed, n_genes=len(shared), spearman_z_vs_t=rho, spearman_lfc_vs_t=rho_real_lfc,
                 null_lfc_mean=rho_null.mean(), null_lfc_sd=rho_null.std(),
                 p_lfc=(1 + (np.abs(rho_null) >= abs(rho_real_lfc)).sum()) / (1 + n_null))
    return out, agree


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--n-null", type=int, default=100)
    ap.add_argument("--mc", type=int, default=20)
    ap.add_argument("--subtypes", nargs="*", default=["all cells", "A1", "A3", "B2", "B4", "T1"])
    args = ap.parse_args()
    gur_t = pd.read_csv(T / "external_gur_gene_effects.csv", index_col=0)["t_age"]

    per_seed, agree = [], []
    for s in args.seeds:
        o, ag = run_seed(s, args.n_null, args.mc, gur_t)
        per_seed.append(o)
        agree.append(ag)
        log("seed", s, "done;", {k: round(v, 3) if isinstance(v, float) else v for k, v in ag.items()})
    allp = pd.concat(per_seed)
    g = allp.groupby(["subtype", "gene"])
    res = pd.DataFrame({"lfc_mean": g.lfc.mean(), "z_mean": g.z.mean(),
                        "sign_agree": g.z.apply(lambda v: abs(np.sign(v).sum()) == len(v)),
                        "p_max": g.p.max(), "p_norm_max": g.p_norm.max()}).reset_index()
    wide = allp.pivot_table(index=["subtype", "gene"], columns="seed", values="p").add_prefix("p_seed").reset_index()
    res = res.merge(wide, on=["subtype", "gene"])
    res["q"] = res.groupby("subtype").p_max.transform(bh)
    res["q_norm"] = res.groupby("subtype").p_norm_max.transform(bh)
    res = res.sort_values(["subtype", "z_mean"], ascending=[True, False])
    res.to_csv(T / "mrvi_gur_age_genes.csv", index=False)
    pd.DataFrame(agree).to_csv(T / "mrvi_gur_age_genes_vs_pseudobulk.csv", index=False)

    sets = mk.gene_sets()
    universe = set(res.gene)
    rows, gsea = [], []
    import gseapy as gp
    for st in args.subtypes:
        r = res[(res.subtype == st) & res.sign_agree].set_index("gene").z_mean.sort_values()
        lists = {"up with age": set(r.index[-TOP:]), "down with age": set(r.index[:TOP])}
        for direction, genes in lists.items():
            for name, gs in sets.items():
                if not (name.startswith("GTEx Skin") or name in ("SenMayo", "GenAge (human)")):
                    continue
                gs = set(gs) & universe
                k, K, N = len(genes & gs), len(gs), len(universe)
                rows.append(dict(subtype=st, direction=direction, gene_set=name, set_in_universe=K, overlap=k,
                                 expected=TOP * K / N, p=hypergeom.sf(k - 1, N, K, TOP) if K else np.nan,
                                 genes=",".join(sorted(genes & gs))))
        rk = res[res.subtype == st].set_index("gene").z_mean.sort_values(ascending=False)
        pre = gp.prerank(rnk=rk, gene_sets={k: v for k, v in sets.items()}, permutation_num=1000, min_size=10,
                         max_size=500, seed=config.SEED, threads=4, outdir=None, verbose=False)
        t = pre.res2d[["Term", "NES", "NOM p-val", "FDR q-val"]].rename(columns={"Term": "gene_set"})
        t.insert(0, "subtype", st)
        gsea.append(t)
    ov = pd.DataFrame(rows)
    ov.to_csv(T / "mrvi_gur_age_genes_overlap.csv", index=False)
    gs_tab = pd.concat(gsea)
    gs_tab.to_csv(T / "mrvi_gur_age_genes_gsea.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 80)
    print(pd.DataFrame(agree).round(3).to_string(index=False))
    for st in args.subtypes:
        r = res[res.subtype == st]
        print(f"\n{st}: genes q_norm < 0.05: {(r.q_norm < 0.05).sum()} (up {((r.q_norm < 0.05) & (r.z_mean > 0)).sum()})"
              f" | p_max < 0.05 in every seed: {(r.p_max < 0.05).sum()}")
        print("  up:  ", ", ".join(r[r.sign_agree].head(15).gene))
        print("  down:", ", ".join(r[r.sign_agree].tail(15).gene[::-1]))
    print(ov[ov.p < 0.05].drop(columns="genes").round(4).to_string(index=False))
    print(gs_tab[gs_tab["FDR q-val"].astype(float) < 0.25].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
