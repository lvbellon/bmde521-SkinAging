"""Do Gur fibroblast subtype proportions change with age? (2026-12-03) Explains why UNAGI's gene directions (within
stage-to-stage paths) can disagree with the donor-level trend over all fibroblasts (unagi_gur_direction_check.csv):
if a subtype with high CTSK / MMP2 / DCN becomes more frequent with age, the overall trend rises even when expression
falls inside each subtype (Simpson's paradox).

Per subtype: share of each donor's fibroblasts; Spearman with donor age over the 91 donors; mean share per stage
(young 18-39 / middle 40-59 / old >= 60); permutation p (2,000 permutations of donor ages) and Benjamini-Hochberg q.
Also, for CTSK, MMP2, DCN: mean expression per subtype, to see which subtypes carry them.
Output: results/tables/unagi_gur_composition.csv, unagi_gur_subtype_markers.csv
Usage: python scripts/unagi_composition.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402

ROOT = Path.home() / "bmde521_data" / "unagi"
TABLES = Path(__file__).resolve().parents[1] / "results" / "tables"
GENES = ["CTSK", "MMP2", "DCN", "ADH1B", "DPP4", "PLA2G2A"]

a = ad.read_h5ad(ROOT / "gur" / "dataset.h5ad")
o = a.obs.assign(sub=a.obs["name.simple"].astype(str))
share = pd.crosstab(o.donor, o["sub"], normalize="index")
donor = o.drop_duplicates("donor").set_index("donor").loc[share.index]
age, stage = donor.age.astype(float).values, donor.stage.astype(str).values
rng = np.random.default_rng(0)
perms = [rng.permutation(age) for _ in range(2000)]
rows = []
for s in share.columns:
    x = share[s].values
    rho = spearmanr(x, age).statistic
    null = np.array([spearmanr(x, p).statistic for p in perms])
    rows.append(dict(subtype=s, cells=int((o["sub"] == s).sum()), donors_with=int((x > 0).sum()), rho_age=rho,
                     p_perm=((np.abs(null) >= abs(rho) - 1e-12).sum() + 1) / (len(null) + 1),
                     **{f"mean_share_stage{k}": x[stage == k].mean() for k in ("0", "1", "2")}))
tab = pd.DataFrame(rows)
tab["q_bh"] = multipletests(tab.p_perm, method="fdr_bh")[1]
tab = tab.sort_values("rho_age")
tab.to_csv(TABLES / "unagi_gur_composition.csv", index=False)
pd.set_option("display.width", 200)
print(tab.round(3).to_string(index=False))
genes = [g for g in GENES if g in a.var_names]
X = a[:, genes].X
X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
mk = pd.DataFrame(X, columns=genes).assign(sub=o["sub"].values).groupby("sub").mean()
mk.to_csv(TABLES / "unagi_gur_subtype_markers.csv")
print("\nmean log-normalised expression per subtype\n", mk.round(2).to_string())
