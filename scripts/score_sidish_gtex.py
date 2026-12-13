"""Amendment 4 scoring: do SIDISH "older-like" scores (learned from GTEx bulk ages only) separate old from young Gur women?

| Score | Definition |
|---|---|
| mean_risk (primary) | mean cell risk value per person, z-scored over the 53 people within each seed, averaged over seeds |
| share_high (secondary) | share of the person's cells labelled high-risk ("h"), averaged over seeds |
| AUC | 17 young vs 7 old women (Mann-Whitney / pair count) |
| p | 2,000 permutations of old labels among the 24 women; p = (1 + #null >= observed) / (1 + n) |
| CI | 4,000 person bootstraps (young and old women resampled separately), percentile 95 % |
| C-index | SIDISH's own held-out GTEx concordance (last iteration), mean over seeds; < 0.6 = bulk model did not learn age |

Output: results/tables/sidish_gtex.csv. Usage: python scripts/score_sidish_gtex.py
"""
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

DATA = Path.home() / "bmde521_data"
T = Path(__file__).resolve().parents[1] / "results" / "tables"


def people():
    a = ad.read_h5ad(DATA / "processed" / "combined_full_gur.h5ad", backed="r")
    o = a.obs[(a.obs.dataset.astype(str) == "Gur_2022_external").values].copy()
    person = pd.read_csv(DATA / "processed" / "gur_sample_person.csv").set_index("sample").person
    o["person"] = o.donor_id.astype(str).map(person)
    return o.groupby("person", observed=True).agg(sex=("sex", "first"), grp=("age_group", "first"))


def auc(y, o):
    return (np.sign(o[None, :] - y[:, None]) + 1).mean() / 2


def main(n_perm=2000, n_boot=4000):
    P = people()
    women = P[(P.sex == "female") & P.grp.isin(["young", "old"])]
    rng = np.random.default_rng(0)
    rows = []
    for bulk in ("fibro", "skin"):
        runs = sorted((DATA / "sidish").glob(f"{bulk}_s*/cells.csv"))
        if not runs:
            continue
        mr, sh, ci = [], [], []
        for f in runs:
            c = pd.read_csv(f, index_col=0)
            m = c.groupby("person").risk_value.mean()
            mr.append((m - m.mean()) / m.std())
            sh.append(c.assign(h=c.SIDISH.eq("h")).groupby("person").h.mean())
            ci.append(json.loads((f.parent / "run.json").read_text())["test_ci"][-1])
        for name, s in (("mean_risk", pd.concat(mr, axis=1).mean(axis=1)),
                        ("share_high", pd.concat(sh, axis=1).mean(axis=1))):
            s = s.loc[women.index]
            old = (women.grp == "old").values
            v = s.values
            obs = auc(v[~old], v[old])
            null = []
            for _ in range(n_perm):
                p = rng.permutation(old)
                null.append(auc(v[~p], v[p]))
            pval = (1 + np.sum(np.array(null) >= obs)) / (1 + n_perm)
            y, o = v[~old], v[old]
            bs = [auc(rng.choice(y, len(y)), rng.choice(o, len(o))) for _ in range(n_boot)]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            rows.append(dict(bulk=bulk, score=name, n_seeds=len(runs), auc=obs, ci_lo=lo, ci_hi=hi, p_perm=pval,
                             gtex_test_cindex=float(np.mean(ci)), n_young=len(y), n_old=len(o)))
    df = pd.DataFrame(rows)
    df.to_csv(T / "sidish_gtex.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
