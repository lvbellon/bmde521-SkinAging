"""Does the 3,000-HVG feature set limit the age signal? (2026-12-07)

Our HVG (selected on Skin Explorer for integration) hold only 11 % of the genes expressed in Gur fibroblasts and
14-27 of Gur's top 100-200 person-level age genes (= chance; results/tables/gur_age_t_allgenes.csv). The age effect is
diffuse (MrVI), so dropping 89 % of genes may cap every method. Test on the Gur-alone reference (PCA of Gur only),
same people / pairs / probe as evaluate_gur.py:

| Gene set | Genes |
|---|---|
| our HVG (as now) | Skin Explorer HVG present in Gur |
| Gur HVG 3000 | 3,000 HVG selected inside Gur (seurat_v3 on counts) |
| Gur HVG 8000 | 8,000 HVG selected inside Gur |
| all expressed | genes detected in >= 1 % of Gur cells |

Output: results/tables/gur_gene_coverage.csv. Usage: python scripts/gur_gene_coverage.py
"""
import importlib.util
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config, gur, metrics  # noqa: E402

_spec = importlib.util.spec_from_file_location("eg", Path(__file__).with_name("evaluate_gur.py"))
eg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eg)
STEELE = Path.home() / "bmde521_data" / "external" / "steele" / "human_dermal_fibroblast_atlas.h5ad"


def main():
    rng = np.random.default_rng(config.SEED)        # same draws as evaluate_gur.py
    adata = ad.read_h5ad(eg.DATA, backed="r")
    obs = gur.to_person_level(adata.obs.copy())
    g = obs.dataset.astype(str).values == eg.GUR
    og = obs[g]
    donors = og.donor_key.values.astype(str)
    y = (og.age_group.values.astype(str) == "old").astype(int)
    lab = og.drop_duplicates("donor_key").set_index("donor_key").age_group.astype(str)
    young, old = lab.index[lab == "young"].values, lab.index[lab == "old"].values
    all_pairs = [(a, b) for a in young for b in old]
    pairs = [all_pairs[i] for i in rng.choice(len(all_pairs), min(150, len(all_pairs)), replace=False)]
    keep = np.isin(donors, np.concatenate([young, old]))

    st = ad.read_h5ad(STEELE, backed="r")
    raw_names = pd.Index(og.index.str.removeprefix("gur_"))     # combined file prefixes Gur cells with "gur_"
    a = st[st.obs_names.isin(raw_names)].to_memory()
    a = ad.AnnData(a.raw.X if a.raw is not None else a.X, obs=a.obs,
                   var=pd.DataFrame(index=(a.raw.var if a.raw is not None else a.var)["feature_name"].astype(str).values))
    a.var_names_make_unique()
    a = a[raw_names].copy()                                    # same cells, same order
    print("cells matched:", a.n_obs, "of", len(og), flush=True)
    ours = [x for x in adata.var_names if x in set(a.var_names)]
    det = np.asarray((a.X > 0).mean(0)).ravel() >= 0.01
    sets = {"our HVG (as now)": ours, "all expressed": list(a.var_names[det])}
    for n in (3000, 8000):
        h = sc.pp.highly_variable_genes(a[:, det].copy(), n_top_genes=n, flavor="seurat_v3", inplace=False)
        sets[f"Gur HVG {n}"] = list(a.var_names[det][h.highly_variable.values])
    rows = []
    for name, genes in sets.items():
        b = a[:, genes].copy()
        sc.pp.normalize_total(b, target_sum=1e4)
        sc.pp.log1p(b)
        for d in (50, 10):
            sc.pp.pca(b, n_comps=d, random_state=config.SEED)
            z = b.obsm["X_pca"]
            cell_auc, donor_auc = eg.pair_auc(z[keep], y[keep], donors[keep], pairs)
            rows.append(dict(gene_set=name, n_genes=len(genes), pcs=d, cell_auc=cell_auc, donor_auc=donor_auc))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(config.TABLE_DIR / "gur_gene_coverage.csv", index=False)


if __name__ == "__main__":
    main()
