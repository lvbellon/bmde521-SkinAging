"""Score Amendment 6 test A: is scCross's perturbation gene ranking age specific? (pre-registered 2026-12-09)

Input: ~/bmde521_data/sccross/gur/scores/{real,shuf1..shuf24}.csv from scripts/run_sccross_perturb.py.
For each score ("up", "down"): Spearman correlation of the 500 gene scores between every two label sets, and the
Jaccard overlap of their top-20 genes.
  T_real = mean agreement of the real ranking with the 24 shuffled rankings
  T_i    = mean agreement of shuffled ranking i with the other 23 shuffled rankings
  p      = (1 + #{i: T_i <= T_real}) / 25            (real is "age specific" if it is the odd one out)
  gap    = mean shuffled-vs-shuffled - mean real-vs-shuffled, 95 % CI from 4,000 bootstraps over the 24 shuffles
Claim (frozen rule): "age specific" only if p < 0.05 AND the gap CI excludes 0 (primary: Spearman of "up").
Diagnostic: Spearman(up, down) in the real run (a gene-specific score should not rank up and down alike).
Output: results/tables/sccross_perturb_null.csv, sccross_perturb_pairs.csv
Run with any environment that has pandas/scipy (e.g. ~/.venvs/sccross/bin/python).
"""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

D = Path.home() / "bmde521_data" / "sccross" / "gur" / "scores"
T = Path(__file__).resolve().parents[1] / "results" / "tables"
N_SHUF, TOP = 24, 20
sets = ["real"] + [f"shuf{i}" for i in range(1, N_SHUF + 1)]
S = {s: pd.read_csv(D / f"{s}.csv").set_index("gene") for s in sets}
genes = S["real"].index


def agree(kind, measure):
    m = np.ones((len(sets), len(sets)))
    for i, j in combinations(range(len(sets)), 2):
        a, b = S[sets[i]].loc[genes, kind], S[sets[j]].loc[genes, kind]
        if measure == "spearman":
            v = spearmanr(a, b).correlation
        else:
            ta, tb = set(a.nlargest(TOP).index), set(b.nlargest(TOP).index)
            v = len(ta & tb) / len(ta | tb)
        m[i, j] = m[j, i] = v
    return m


rows, pairs, rng = [], [], np.random.default_rng(0)
for kind in ("up", "down"):
    for measure in ("spearman", "top20_jaccard"):
        m = agree(kind, measure)
        rs = m[0, 1:]
        ss = m[1:, 1:]
        off = ~np.eye(N_SHUF, dtype=bool)
        t_real = rs.mean()
        t_i = np.array([ss[i, off[i]].mean() for i in range(N_SHUF)])
        p = (1 + (t_i <= t_real).sum()) / (N_SHUF + 1)
        gap = ss[off].mean() - t_real
        boots = []
        for _ in range(4000):
            k = rng.choice(N_SHUF, N_SHUF, replace=True)
            sub = ss[np.ix_(k, k)]
            o = ~np.equal.outer(k, k)
            boots.append(sub[o].mean() - rs[k].mean())
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append({"score": kind, "measure": measure, "real_vs_shuffled": t_real,
                     "shuffled_vs_shuffled": ss[off].mean(), "gap": gap, "gap_lo": lo, "gap_hi": hi, "p": p,
                     "claim_age_specific": bool(p < 0.05 and lo > 0)})
        for i, j in combinations(range(len(sets)), 2):
            pairs.append({"score": kind, "measure": measure, "a": sets[i], "b": sets[j], "value": m[i, j],
                          "type": "real_vs_shuffled" if i == 0 else "shuffled_vs_shuffled"})
r = S["real"].loc[genes]
out = pd.DataFrame(rows)
out["diag_up_down_spearman_real"] = spearmanr(r["up"], r["down"]).correlation
out["n_genes"] = len(genes)
T.mkdir(parents=True, exist_ok=True)
out.to_csv(T / "sccross_perturb_null.csv", index=False)
pd.DataFrame(pairs).to_csv(T / "sccross_perturb_pairs.csv", index=False)
print(out.to_string(index=False))
