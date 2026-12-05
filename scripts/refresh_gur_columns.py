"""Refresh the gur_* columns of the scVI-Age / scCobra-Age summary tables from their re-run <name>_gur.csv
(person level, 2026-12-05; src/gur.py). Same columns as evaluate_scvi_age.py joins; nothing else changes (the
selection rule uses only integration metrics, not Gur).
Usage: python scripts/refresh_gur_columns.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402

NAMES = ["scvi_age_v1", "scvi_age_v2", "sccobra_age_v1", "sccobra_age_v2", "sccobra_age_v3"]
COLS = ["cell_auc", "donor_auc", "spearman", "spearman_p", "gur_mixing", "gur_celltype_kept"]

for name in NAMES:
    f = config.TABLE_DIR / f"{name}.csv"
    tab = pd.read_csv(f, index_col=0)
    gur = pd.read_csv(config.TABLE_DIR / f"{name}_gur.csv").set_index("method")[COLS].add_prefix("gur_")
    gur = gur.rename(columns={"gur_gur_mixing": "gur_mixing", "gur_gur_celltype_kept": "gur_celltype_kept"})
    cols = [c for c in gur.columns if c in tab.columns]
    assert set(tab.index) <= set(gur.index), f"{name}: methods missing in {name}_gur.csv"
    tab[cols] = gur.loc[tab.index, cols].values
    tab.to_csv(f)
    print(name, "refreshed:", cols)
