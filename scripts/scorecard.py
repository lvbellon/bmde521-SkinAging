"""Method scorecard under the frozen analysis plan (rewritten 2026-12-08; replaces the 2026-12-07 version).

One row per method family (families and seeds as in scripts/gur_person_ci.py). Every Gur number is PERSON level
(53 people; main endpoint: 17 young vs 7 old women). Sources (results/tables/):

| Column | Source | Note |
|---|---|---|
| Women AUC linear / kNN [95 % CI] | gur_person_ci.csv | main endpoint; CI over people (+ seeds) |
| Linear diff vs scVI [95 % CI] | gur_person_ci_diff.csv | claim rule: "better" only if the CI excludes 0 |
| Passes selection rule | scvi_age_v2_celltype_robust.csv, scvi_age_newversions_celltype_robust.csv | iLISI and averaged KMeans ARI within 0.02 of lambda 0 (no age labels); age-module rows only |
| Gur cells kept | gur_external, gur_seeds_all, gur_v3, gur_v4 (person-level tables) | share of Gur cells next to fibroblasts |
| Person structure (Skin Explorer) | person_structure.csv | label-free; circular for v4 / v4g |
| Sim strong partial / full | simulation_embedding.csv | added age signal in fibroblasts; "full" = age equals dataset |
Output: results/tables/scorecard.csv. Usage: python scripts/scorecard.py
"""
import importlib.util
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402

T = config.TABLE_DIR
_spec = importlib.util.spec_from_file_location("gpc", Path(__file__).with_name("gur_person_ci.py"))
gpc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gpc)
FAMILIES = gpc.FAMILIES
SIM = {"No integration (PCA)": "pca", "Harmony": "harmony", "CellANOVA": "cellanova", "scCobra": "sccobra",
       "scVI": "scvi", "scVI-Age v2": "scvi_age"}


def fmt(v, lo, hi):
    return f"{v:.2f} [{lo:.2f}, {hi:.2f}]"


def rule_table():
    out = {}
    for f in ("scvi_age_v2_celltype_robust.csv", "scvi_age_newversions_celltype_robust.csv"):
        r = pd.read_csv(T / f, index_col=0)
        r["setting"] = [re.sub(r"_s\d+$", "", i) for i in r.index]
        m = r.groupby("setting")[["iLISI", "kmeans_ari_robust"]].mean()
        b = m.loc["scvi_age_la0_ad0"]
        for s, row in m.iterrows():
            out[s] = bool(row.iLISI >= b.iLISI - 0.02 and row.kmeans_ari_robust >= b.kmeans_ari_robust - 0.02)
    return out


def main():
    ci = pd.read_csv(T / "gur_person_ci.csv").set_index(["family", "probe"])
    diff = pd.read_csv(T / "gur_person_ci_diff.csv").set_index(["comparison", "probe"])
    kept = pd.concat([pd.read_csv(T / f)[["method", "gur_celltype_kept"]] for f in
                      ("gur_external.csv", "gur_seeds_all.csv", "gur_v3.csv", "gur_v4.csv", "gur_geneformer.csv", "gur_reweight.csv") if (T / f).exists()]) \
        .drop_duplicates("method", keep="last")
    ps = pd.read_csv(T / "person_structure.csv")
    sim = pd.read_csv(T / "simulation_embedding.csv")
    sim = sim[(sim.cell_type == "Fibroblasts") & (sim.strength == "strong")]
    rule = rule_table()
    rows = []
    for fam, rx in FAMILIES.items():
        if (fam, "linear") not in ci.index:
            continue
        lin, knn = ci.loc[(fam, "linear")], ci.loc[(fam, "knn")]
        r = {"Method": fam, "Seeds": int(lin.n_seeds),
             "Women AUC linear [95% CI]": fmt(lin.auc_women, lin.ci_low, lin.ci_high),
             "Women AUC kNN [95% CI]": fmt(knn.auc_women, knn.ci_low, knn.ci_high)}
        if (f"{fam} - scVI", "linear") in diff.index:
            x = diff.loc[(f"{fam} - scVI", "linear")]
            r["Linear diff vs scVI [95% CI]"] = f"{x['diff']:+.2f} [{x.ci_low:+.2f}, {x.ci_high:+.2f}]"
        elif (f"scVI - {fam}", "linear") in diff.index:   # stored the other way round: flip sign and bounds
            x = diff.loc[(f"scVI - {fam}", "linear")]
            r["Linear diff vs scVI [95% CI]"] = f"{-x['diff']:+.2f} [{-x.ci_high:+.2f}, {-x.ci_low:+.2f}]"
        setting = re.sub(r"\(.*\)\??$", "", rx)
        if setting.startswith("scvi_age"):
            r["Passes selection rule"] = {True: "yes", False: "no"}.get(rule.get(setting), "–")
        k = kept[kept.method.str.fullmatch(rx)]
        if len(k):
            r["Gur cells kept"] = round(k.gur_celltype_kept.mean(), 2)
        p = ps[ps.method.str.fullmatch(rx)]
        if len(p):
            r["Person structure (Skin Explorer)"] = round(p.rho_skin_explorer.mean(), 2)
        if fam in SIM:
            s = sim[sim.method == SIM[fam]].groupby("level").added_signal.mean()
            r["Sim strong partial / full"] = f"{s.get('partial', float('nan')):.2f} / {s.get('full', float('nan')):.2f}"
        rows.append(r)
    d = pd.DataFrame(rows)
    d.to_csv(T / "scorecard.csv", index=False)
    pd.set_option("display.width", 300)
    print(d.to_string(index=False))


if __name__ == "__main__":
    main()
