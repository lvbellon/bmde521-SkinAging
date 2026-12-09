"""Positive evidence (code_agent_handoff.md, section 7a): ageing-marker overlap and ageing-pathway enrichment.

Where: inside the EXTERNAL Gur 2022 fibroblasts (91 healthy donors, never used for training or tuning), so no method has
seen these ages. For each method, corrected expression of the Gur cells -> donor pseudobulk -> per-gene age effect
(t of age in expr ~ age + sex). Reference = Gur alone, no integration (log CPM of raw counts).

| Metric | How |
|---|---|
| Agreement with reference | Spearman of per-gene age t (method vs Gur alone); overlap of the top 200 genes by abs(t) |
| Marker overlap | top 200 age genes vs GenAge (human), SenMayo, GTEx Skin ageing signatures: count, odds ratio, hypergeometric p |
| Pathway enrichment | preranked GSEA on age t: Hallmark, Reactome cellular senescence / SASP, KEGG cellular senescence, SenMayo, GenAge, GTEx Skin ageing |

Methods with corrected expression: scVI and scVI-Age v2 (lambda 10) (3 seeds each, retrained here, transform_batch =
all datasets), CellANOVA (denoised). scCobra has no corrected expression. Genes: our HVG present in Gur (2,446).
Marker and pathway sets are used ONLY here (evaluation), never in training or gene selection.
Gene sets: <data>/external/genesets/ (Enrichr libraries via gseapy, MSigDB SAUL_SEN_MAYO, GenAge human build).
Outputs (results/tables/): markers_gene_effects.csv, markers_overlap.csv, markers_gsea.csv
Usage: python scripts/run_markers_pathways.py [--seeds 3] [--save-pseudobulk]
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import hypergeom, spearmanr  # noqa: E402

from src import config, gur, scvi_age  # noqa: E402
from src import gpu_baselines as gb  # noqa: E402

DATA = config.PROCESSED_DIR / "combined_hvg_gur.h5ad"
GS = Path.home() / "bmde521_data" / "external" / "genesets"
GUR = "Gur_2022_external"
T = config.TABLE_DIR
TOP = 200
PB_CACHE = config.PROCESSED_DIR / "markers_pseudobulk.pkl"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def gene_sets():
    lib = json.loads((GS / "enrichr_libraries.json").read_text())
    sets = {f"Hallmark: {k}": v for k, v in lib["MSigDB_Hallmark_2020"].items()}
    for k in ["Cellular Senescence R-HSA-2559583", "Senescence-Associated Secretory Phenotype (SASP) R-HSA-2559582"]:
        sets[f"Reactome: {k.split(' R-HSA')[0]}"] = lib["Reactome_2022"][k]
    sets["KEGG: Cellular senescence"] = lib["KEGG_2021_Human"]["Cellular senescence"]
    for k, v in lib["GTEx_Aging_Signatures_2021"].items():
        if k.startswith("GTEx Skin 20-29 vs 60-69") or k.startswith("GTEx Skin 20-29 vs 70-79"):
            sets[k] = v
    sen = json.loads((GS / "senmayo.json").read_text())
    sets["SenMayo"] = sen["SAUL_SEN_MAYO"]["geneSymbols"]
    sets["GenAge (human)"] = list(pd.read_csv(GS / "genage" / "genage_human.csv").symbol.dropna().astype(str))
    return sets


def donor_pseudobulk(expr, donors):
    e = expr.toarray() if hasattr(expr, "toarray") else np.asarray(expr)
    return pd.DataFrame(e).groupby(donors).mean()


def age_t(pb, info):
    X = np.column_stack([np.ones(len(info)), info.age.values, (info.sex.values == "female")]).astype(float)
    Y = pb.values
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    res = Y - X @ beta
    se = np.sqrt((res ** 2).sum(0) / (len(info) - 3) * np.linalg.pinv(X.T @ X)[1, 1])
    return pd.Series(beta[1] / np.where(se > 0, se, np.nan), index=pb.columns)


def overlap_rows(name, t, universe, sets):
    top = set(t.abs().sort_values(ascending=False).index[:TOP])
    N = len(universe)
    rows = []
    for s, genes in sets.items():
        if not (s in ("SenMayo", "GenAge (human)") or s.startswith("GTEx Skin")):
            continue
        K = len(set(genes) & universe)
        k = len(set(genes) & top)
        odds = (k / max(TOP - k, 1)) / (max(K - k, 1) / max(N - K - TOP + k, 1))
        rows.append(dict(method=name, gene_set=s, set_in_universe=K, in_top200=k, expected=TOP * K / N,
                         odds_ratio=odds, p=hypergeom.sf(k - 1, N, K, TOP)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--save-pseudobulk", action="store_true",
                    help=f"also save the per-person pseudobulks to {PB_CACHE.name} (for markers_null.py)")
    args = ap.parse_args()
    import gseapy as gp
    adata = ad.read_h5ad(DATA)
    adata.X = adata.X.tocsr()
    g = (adata.obs.dataset.astype(str) == GUR).values
    gi = np.where(g)[0]
    pobs = gur.to_person_level(adata.obs)   # pseudobulk per PERSON (53), not per sample (91); training data unchanged
    donors = pobs.donor_key.astype(str).values[g]
    info = pobs[g].drop_duplicates("donor_key").set_index("donor_key")[["age_used", "sex"]].rename(
        columns={"age_used": "age"})
    present = np.asarray(adata.X[gi].sum(0)).ravel() > 0
    genes = adata.var_names[present]

    pbs = {}
    # reference: Gur alone, no integration (log CPM over our HVG present in Gur)
    raw = adata.X[gi][:, present]
    lib = np.asarray(raw.sum(1)).ravel()
    pbs["Gur alone (reference)"] = donor_pseudobulk(raw.multiply(1e6 / lib[:, None]).log1p(), donors)
    # scVI (lambda 0) and scVI-Age v2 (lambda 10), several seeds
    batches = sorted(adata.obs.dataset.astype(str).unique())
    for la, label in [(0.0, "scVI"), (10.0, "scVI-Age")]:
        for s in range(args.seeds):
            t0 = time.time()
            _, model, _ = scvi_age.run_scvi_age(adata, lambda_age=la, version="v2", seed=config.SEED + s)
            expr = model.get_normalized_expression(indices=gi, library_size=1e4, transform_batch=batches, return_numpy=True)
            pbs[f"{label} (seed {s})"] = donor_pseudobulk(np.log1p(expr[:, present]), donors)
            log(label, "seed", s, f"{time.time() - t0:.0f}s")
    # CellANOVA denoised
    t0 = time.time()
    pool = gb.cellanova_control_pool(adata[~g])
    _, _, den = gb.run_cellanova(adata, n_pcs=10, control_pool=pool, return_denoised=True)
    pbs["CellANOVA"] = donor_pseudobulk(np.asarray(den)[gi][:, present], donors)
    log("cellanova", f"{time.time() - t0:.0f}s")

    if args.save_pseudobulk:
        import pickle
        for pb in pbs.values():
            pb.columns = genes
        with open(PB_CACHE, "wb") as fh:
            pickle.dump(dict(pbs=pbs, info=info, genes=list(genes)), fh)
        log("saved", PB_CACHE)
    sets = gene_sets()
    universe = set(genes)
    ts, ov, gs_rows = {}, [], []
    for name, pb in pbs.items():
        pb.columns = genes
        t = age_t(pb.loc[info.index], info).dropna()
        ts[name] = t
        ov += overlap_rows(name, t, set(t.index), sets)
        pre = gp.prerank(rnk=t.sort_values(ascending=False), gene_sets=sets, min_size=10, max_size=1000,
                         permutation_num=1000, seed=config.SEED, threads=4, outdir=None, verbose=False)
        r = pre.res2d[["Term", "NES", "FDR q-val", "Lead_genes"]].copy()
        r["method"] = name
        gs_rows.append(r)
        log("prerank", name)
    eff = pd.DataFrame(ts)
    eff.to_csv(T / "markers_gene_effects.csv")
    ref = eff["Gur alone (reference)"]
    top_ref = set(ref.abs().sort_values(ascending=False).index[:TOP])
    agree = pd.DataFrame({m: dict(spearman_vs_reference=spearmanr(eff[m], ref, nan_policy="omit").statistic,
                                  top200_overlap_with_reference=len(set(eff[m].abs().sort_values(ascending=False).index[:TOP])
                                                                     & top_ref))
                          for m in eff}).T
    agree.to_csv(T / "markers_agreement.csv")
    ov = pd.DataFrame(ov)
    ov.to_csv(T / "markers_overlap.csv", index=False)
    gsea = pd.concat(gs_rows, ignore_index=True)
    gsea.to_csv(T / "markers_gsea.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 45)
    print("\nAgreement with Gur alone\n", agree.round(3).to_string())
    print("\nMarker overlap (top 200)\n", ov.pivot_table(index="method", columns="gene_set", values="in_top200").to_string())
    panel = [k for k in sets if not k.startswith("Hallmark") or any(w in k for w in
             ["INFLAMMATORY", "Inflammatory", "TNF", "Interferon", "Epithelial", "IL-6", "Complement"])]
    gsea["NES"] = pd.to_numeric(gsea.NES, errors="coerce")
    print("\nGSEA NES (panel)\n", gsea[gsea.Term.isin(panel)].pivot_table(index="Term", columns="method", values="NES")
          .round(2).to_string())


if __name__ == "__main__":
    main()
