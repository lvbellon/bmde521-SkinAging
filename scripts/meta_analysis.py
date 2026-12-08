"""Meta-analysis of held-out people across cohorts (2026-12-08, Amendment 1 of the frozen plan; exploratory).

Per method family (families and seeds as scripts/gur_person_ci.py), young (< 40) vs old (>= 60) donor AUC, linear
probe, within each cohort that has held-out young and old people:

| Cohort | People | AUC |
|---|---|---|
| Gur, women | 17 young, 7 old | gur_women.csv (main endpoint), mean over seeds |
| Skin Explorer wide-age datasets (Belote, Boldo, Tabib, Zou) | 1 young + 1 old TEST donor each (ages of test donors never enter any training) | metrics.age_signal(scheme="test_donors"), mean over cell types and seeds |
| Theocharidis | 1 person under 40 | not usable as a young-vs-old cohort (only one young person); reported in the old-men check instead |

Pooling: inverse-variance weights. With 1 young + 1 old person the Hanley-McNeil variance degenerates (AUC 0 or 1 ->
variance 0), so every cohort uses the variance of the AUC under no effect, which depends only on the numbers of people:
var0 = (n_young + n_old + 1) / (12 n_young n_old) (Mann-Whitney). Fixed effect = main; DerSimonian-Laird random
effects = sensitivity. Difference to scVI per cohort, variance var0(method) + var0(scVI) (conservative: ignores the
positive correlation between methods on the same people).
Output: results/tables/meta_analysis.csv (per cohort), meta_analysis_pooled.csv
Usage: python scripts/meta_analysis.py
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config, gur, metrics  # noqa: E402

T = config.TABLE_DIR
_spec = importlib.util.spec_from_file_location("gpc", Path(__file__).with_name("gur_person_ci.py"))
gpc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gpc)
SKIP = {"Gur alone (reference)", "Gur alone, 10 PCs (same size as integrated)"}   # no Skin Explorer cells


def var0(n_y, n_o):
    return (n_y + n_o + 1) / (12 * n_y * n_o)


def pool(est, var):
    est, var = np.asarray(est, float), np.asarray(var, float)
    w = 1 / var
    fe = (w * est).sum() / w.sum()
    se_fe = np.sqrt(1 / w.sum())
    q = (w * (est - fe) ** 2).sum()
    tau2 = max(0.0, (q - (len(est) - 1)) / (w.sum() - (w ** 2).sum() / w.sum())) if len(est) > 1 else 0.0
    wr = 1 / (var + tau2)
    re_ = (wr * est).sum() / wr.sum()
    return dict(fixed=fe, fixed_low=fe - 1.96 * se_fe, fixed_high=fe + 1.96 * se_fe, random=re_,
                random_low=re_ - 1.96 * np.sqrt(1 / wr.sum()), random_high=re_ + 1.96 * np.sqrt(1 / wr.sum()),
                tau2=tau2, Q=q, weight_first=w[0] / w.sum())


def main():
    adata = ad.read_h5ad(config.GUR_DATA, backed="r")
    obs_all = gur.to_person_level(adata.obs)
    se = (obs_all.dataset.astype(str) != gur.GUR).values
    obs = obs_all[se]
    wide = json.loads((config.PROCESSED_DIR / "donor_splits.json").read_text())["leave_one_dataset_out"]
    groups = metrics.eligible_groups(obs, wide)
    test = obs[obs.split.astype(str).eq("test") & obs.age_label_ok.astype(bool) & obs.dataset.isin(wide)]
    n_test = test.drop_duplicates("donor_key").groupby(["dataset", "age_group"], observed=True).size().unstack()
    w = pd.read_csv(T / "gur_women.csv")
    w = w[w.probe == "linear"].drop_duplicates("method", keep="last")
    names = [p.stem for p in config.GUR_EMB.glob("*.npy") if not p.stem.endswith(".obs_names")]
    metrics.set_probe("linear")
    rows = []
    for fam, rx in gpc.FAMILIES.items():
        if fam in SKIP:
            continue
        runs = sorted(n for n in names if re.fullmatch(rx, n))
        g = w[w.method.str.fullmatch(rx)]
        if not runs or g.empty:
            continue
        rows.append(dict(family=fam, cohort="Gur (women)", n_young=17, n_old=7, auc=g.auc_women.mean(),
                         seeds=len(g)))
        per = []
        for m in runs:
            z = pd.DataFrame(np.load(config.GUR_EMB / f"{m}.npy"), index=np.load(config.GUR_EMB / f"{m}.obs_names.npy")) \
                .reindex(obs_all.index).values[se]
            r = metrics.age_signal(obs, z, groups, scheme="test_donors")
            per.append(r.groupby("dataset").donor_auc.mean())
        per = pd.concat(per, axis=1).mean(axis=1)
        for ds, auc in per.items():
            if np.isnan(auc):
                continue
            rows.append(dict(family=fam, cohort=ds, n_young=int(n_test.loc[ds, "young"]),
                             n_old=int(n_test.loc[ds, "old"]), auc=auc, seeds=len(runs)))
        print(fam, {r["cohort"][:12]: round(r["auc"], 2) for r in rows if r["family"] == fam}, flush=True)
    tab = pd.DataFrame(rows)
    tab["var0"] = var0(tab.n_young, tab.n_old)
    tab.to_csv(T / "meta_analysis.csv", index=False)

    out = []
    base = tab[tab.family == "scVI"].set_index("cohort")
    for fam, d in tab.groupby("family", sort=False):
        d = d.set_index("cohort")
        r = dict(family=fam, cohorts=len(d), **pool(d.auc, d.var0))
        if fam != "scVI":
            c = d.index.intersection(base.index)
            dd = pool(d.auc[c] - base.auc[c], d.var0[c] + base.var0[c])
            r.update(diff_vs_scvi=dd["fixed"], diff_low=dd["fixed_low"], diff_high=dd["fixed_high"],
                     diff_random=dd["random"])
        out.append(r)
    res = pd.DataFrame(out)
    res.to_csv(T / "meta_analysis_pooled.csv", index=False)
    pd.set_option("display.width", 250)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
