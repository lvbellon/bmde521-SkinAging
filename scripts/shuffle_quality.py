"""How good is each shuffled-age control? (code review finding 3, 2026-12-08)

The shuffled-age runs permute donor ages inside each dataset (src/scvi_age.age_labels, shuffle=True), but most datasets
have only 2-3 labelled train donors, so many donors keep their true age and a shuffle can even run with or against the
true ages. For each training seed used by the shuffled runs: share of donors keeping their exact target, and the
Spearman / Pearson correlation of shuffled vs true targets over donors (within-dataset centred, as the age loss sees
them in v3; raw standardised for v1/v2).
Output: results/tables/shuffle_quality.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402

from src import config, scvi_age  # noqa: E402


def donor_targets(obs, **kw):
    t, m, _ = scvi_age.age_labels(obs, **kw)
    d = pd.DataFrame({"donor": obs.donor_key.astype(str).values, "t": t, "m": m})
    return d[d.m > 0].groupby("donor").t.first()


def main():
    obs = ad.read_h5ad(config.GUR_DATA, backed="r").obs
    rows = []
    for mode, center, used_by in [("classification", False, "v1"), ("regression", False, "v2 / v2m"),
                                  ("regression", True, "v3 / v3b")]:
        true = donor_targets(obs, mode=mode, center_dataset=center)
        for k in range(3):
            sh = donor_targets(obs, mode=mode, center_dataset=center, shuffle=True, seed=config.SEED + k)
            sh = sh.reindex(true.index)
            rows.append(dict(versions=used_by, shuffle_seed=k, n_donors=len(true),
                             kept_exact=float(np.isclose(sh.values, true.values).mean()),
                             spearman=spearmanr(sh, true).statistic, pearson=pearsonr(sh, true).statistic))
    tab = pd.DataFrame(rows)
    tab.to_csv(config.TABLE_DIR / "shuffle_quality.csv", index=False)
    print(tab.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
