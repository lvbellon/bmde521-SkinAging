"""Phase 2 TC development grid on OneK1K ONLY (docs/p2_transfer_clock_design.md). AIDA and lupus rows are never read.

Grid: gene filter {0.05, 0.10, 0.20} x model {enet, ridge} (fits) x target standardisation {z, none, quantile}.
Selection: mean of women and men AUC (old >= 60 vs young < 40), full OneK1K; ties within 0.01 go to the default
(0.10, enet, z). Output: results/tables/tc_dev_grid.csv, tc_dev_selected.json.
"""
import json
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from transferclock import SourceClock, detected, person_test, pseudobulk, read_gtex, residualise

H = Path.home() / "bmde521_data"
OUT = Path(__file__).resolve().parents[1] / "results" / "tables"
DEFAULT = (0.10, "enet", "z")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def onek1k():
    a = ad.read_h5ad(H / "blood" / "blood_cd8.h5ad", backed="r")
    rows = np.where(a.obs.dataset.astype(str).values == "OneK1K")[0]
    sub = a[rows].to_memory()
    genes = sub.var.feature_name.astype(str).values
    pb, cov = pseudobulk(sub.X, sub.obs.person.astype(str).values, genes)
    people = pd.read_csv(H / "blood" / "blood_people.csv", index_col=0).loc[pb.index]
    assert (people.dataset == "OneK1K").all()
    log("OneK1K cells", sub.n_obs, "people", len(pb))
    return sub, genes, pb, cov, people


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    src, meta = read_gtex(H / "external" / "gtex" / "gene_reads_2017-06-05_v8_whole_blood.gct.gz",
                          H / "external" / "gtex" / "GTEx_Analysis_v8_Annotations_SubjectPhenotypesDS.txt")
    log("GTEx whole blood", src.shape)
    sub, genes, pb, cov, people = onek1k()
    rows = []
    for thr in (0.05, 0.10, 0.20):
        g = detected(sub.X, genes, thr)
        for model in ("enet", "ridge"):
            t = time.time()
            clock = SourceClock(model=model).fit(src, meta.age.values, g)
            log("fit", thr, model, "genes", len(clock.genes), f"{time.time() - t:.0f}s")
            for std in ("z", "none", "quantile"):
                sc = clock.transfer(pb, standardise=std)
                r = person_test(sc, people.age.values, people.sex.values, n_perm=1000, n_boot=1000)
                ra = person_test(residualise(sc, np.log(cov[["n_cells", "med_umi"]])), people.age.values,
                                 people.sex.values, n_perm=1000, n_boot=1000)
                rec = dict(threshold=thr, model=model, standardise=std, genes=len(clock.genes))
                for _, x in r.iterrows():
                    rec[f"{x.sex}_auc"], rec[f"{x.sex}_p"] = x.auc, x.p
                    if "ci_low" in x and pd.notna(x.get("ci_low")):
                        rec[f"{x.sex}_ci"] = f"[{x.ci_low:.2f}, {x.ci_high:.2f}]"
                for _, x in ra.iterrows():
                    rec[f"adj_{x.sex}_auc"] = x.auc
                rec["select"] = np.mean([rec["female_auc"], rec["male_auc"]])
                rows.append(rec)
                log(thr, model, std, "women", round(rec["female_auc"], 3), "men", round(rec["male_auc"], 3))
            pd.DataFrame(rows).to_csv(OUT / "tc_dev_grid.csv", index=False)
    t = pd.DataFrame(rows)
    best = t["select"].max()
    d = t[(t.threshold == DEFAULT[0]) & (t.model == DEFAULT[1]) & (t.standardise == DEFAULT[2])].iloc[0]
    pick = d if d["select"] >= best - 0.01 else t.loc[t["select"].idxmax()]
    sel = dict(threshold=float(pick.threshold), model=pick.model, standardise=pick.standardise,
               dev_select=float(pick["select"]), default_select=float(d["select"]), best_select=float(best))
    clock = SourceClock(model=sel["model"]).fit(src, meta.age.values, detected(sub.X, genes, sel["threshold"]))
    sel["gtex_cv_spearman"] = clock.cv_spearman(src, meta.age.values)
    (OUT / "tc_dev_selected.json").write_text(json.dumps(sel, indent=1))
    log("\n" + t.round(3).to_string() + "\n\nselected " + json.dumps(sel))


if __name__ == "__main__":
    main()
