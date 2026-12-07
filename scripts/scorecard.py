"""Method x criteria scorecard (Dr. Ding, Nov 25: age signal vs baselines, positive evidence, negative controls).

One row per method, seeds averaged. All Gur numbers are person level (53 people). Sources (results/tables/):

| Column | Source | Note |
|---|---|---|
| Gur donor AUC linear | gur_external.csv, scvi_age_v2_gur.csv, sccobra_age_v3_gur.csv | young vs old, per person |
| scVI rows | gur_scvi_seeds.csv, nonlinear_probe_scvi_seeds.csv (scripts/scvi_seeds_gur.py) | 3 seeds; the original single run kept for reference |
| Gur donor AUC kNN | nonlinear_probe.csv | not computed for Harmony, CellANOVA, scCobra-Age v3 |
| Sim strong: balanced / partial / full | simulation_embedding.csv | added signal, fibroblasts; age = dataset in "full" |
| Gur cells kept | gur tables (gur_celltype_kept) | share of Gur cells next to fibroblasts |
| KMeans ARI, iLISI | benchmark_scib.csv (baselines), scvi_age_v2.csv / sccobra_age_v3.csv (age variants) | the two files use different cell subsets: compare within a block |
| Markers (agreement z, GTEx direction z, SenMayo z) | markers_null_summary.csv | calibrated vs shuffled person ages; only methods with corrected expression |

Output: results/tables/scorecard.csv. Usage: python scripts/scorecard.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402

T = config.TABLE_DIR

# label: (gur key prefix + gur table, probe prefix, simulation method, scib (table, key prefix), markers family)
ROWS = [
    ("Gur alone (reference, not integrated)", ("gur_external", "reference_d50"), "reference_gur_pca50", None, None,
     "Gur alone (reference)"),
    ("No integration (PCA)", ("gur_external", "unintegrated_pca_d10"), "unintegrated_pca_d10", "pca",
     ("benchmark_scib", "unintegrated_pca_d10"), None),
    ("Harmony", ("gur_external", "harmony_d10"), None, "harmony", ("benchmark_scib", "harmony_d10"), None),
    ("CellANOVA", ("gur_external", "cellanova_d10"), None, "cellanova", ("benchmark_scib", "cellanova_d10"),
     "CellANOVA"),
    ("scCobra", ("gur_external", "sccobra"), "sccobra", "sccobra", ("benchmark_scib", "sccobra"), None),
    ("scVI (3 seeds, 2026-12-07)", ("gur_scvi_seeds", ["scvi_seed0", "scvi_seed1", "scvi_seed2"]),
     ["scvi_seed0", "scvi_seed1", "scvi_seed2"], "scvi", ("benchmark_scib", "scvi"), None),
    ("scVI (original single run)", ("gur_external", "scvi"), "scvi", None, None, None),
    ("scVI-Age, lambda 0 (setup control)", ("scvi_age_v2_gur", "scvi_age_la0_ad0"), "scvi_age_la0_ad0", None,
     ("scvi_age_v2", "scvi_age_la0_ad0"), "scVI"),
    ("scVI-Age v2, lambda 10", ("scvi_age_v2_gur", "scvi_age2_la10_ad0"), "scvi_age2_la10_ad0", "scvi_age",
     ("scvi_age_v2", "scvi_age2_la10_ad0"), "scVI-Age"),
    ("scVI-Age v2, lambda 10, shuffled training ages", ("scvi_age_v2_gur", "scvi_age2_la10_ad0_shuffled"),
     "scvi_age2_la10_ad0_shuffled", None, ("scvi_age_v2", "scvi_age2_la10_ad0_shuffled"), None),
    ("scCobra-Age v3, lambda 10", ("sccobra_age_v3_gur", "sccobra_age3_la10"), None, None,
     ("sccobra_age_v3", "sccobra_age3_la10"), None),
    ("scCobra-Age v3, lambda 10, shuffled training ages", ("sccobra_age_v3_gur", "sccobra_age3_la10_shuffled"),
     None, None, ("sccobra_age_v3", "sccobra_age3_la10_shuffled"), None),
]
MARKER_METRICS = {"Markers: agreement with Gur alone (z)": "agreement: Spearman with Gur alone",
                  "Markers: GTEx 70-79 direction (z)": "direction: GTEx 70-79 Up - Down",
                  "Markers: SenMayo set score (z)": "set score: SenMayo"}


def seeds_of(df, col, key):
    """Rows for a run and its seed copies (key, key_s1, key_s2), not other runs sharing the prefix."""
    v = df[col].astype(str)
    if isinstance(key, list):
        return df[v.isin(key)]
    return df[(v == key) | v.str.fullmatch(rf"{key}_s\d")]


def main():
    tabs = {n: pd.read_csv(T / f"{n}.csv") for n in
            ["gur_external", "scvi_age_v2_gur", "sccobra_age_v3_gur", "nonlinear_probe", "simulation_embedding",
             "benchmark_scib", "scvi_age_v2", "sccobra_age_v3"]}
    probe = pd.concat([tabs["nonlinear_probe"], pd.read_csv(T / "nonlinear_probe_scvi_seeds.csv")])
    tabs["gur_scvi_seeds"] = pd.read_csv(T / "gur_scvi_seeds.csv")
    sim = tabs["simulation_embedding"]
    sim = sim[(sim.cell_type == "Fibroblasts") & (sim.strength == "strong")]
    mk_fp = T / "markers_null_summary.csv"
    mk = pd.read_csv(mk_fp) if mk_fp.exists() else None
    rows = []
    for label, (gtab, gkey), pkey, skey, scib, mfam in ROWS:
        g = seeds_of(tabs[gtab], "method", gkey)
        r = {"Method": label, "n seeds": len(g),
             "Gur donor AUC linear": g.donor_auc.mean()}
        if pkey:
            pk = probe[probe.probe == "knn"]
            r["Gur donor AUC kNN"] = seeds_of(pk, "method", pkey).gur_donor_auc.mean()
        for lvl in ["balanced", "partial", "full"]:
            if skey:
                r[f"Sim strong {lvl}"] = sim[(sim.method == skey) & (sim.level == lvl)].added_signal.mean()
        if "gur_celltype_kept" in g:
            r["Gur cells kept"] = g.gur_celltype_kept.mean()
        if scib:
            s = seeds_of(tabs[scib[0]], "Embedding", scib[1])
            r["KMeans ARI"], r["iLISI"] = s["KMeans ARI"].mean(), s["iLISI"].mean()
        if mk is not None and mfam:
            for col, metric in MARKER_METRICS.items():
                m = mk[(mk.family == mfam) & (mk.metric == metric)]
                if len(m):
                    r[col] = m.z.iloc[0]
        rows.append(r)
    d = pd.DataFrame(rows)
    d.to_csv(T / "scorecard.csv", index=False)
    pd.set_option("display.width", 300)
    print(d.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
