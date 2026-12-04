"""Negative control for the UNAGI pilot (2026-12-03): Gur input with donor ages SHUFFLED.
Run with the UNAGI environment: ~/.venvs/unagi/bin/python scripts/unagi_make_shuffled.py [seed]

The stage (young / middle / old) of each of the 91 Gur donors is permuted across donors (same number of donors per
stage; all cells of a donor keep the same stage), everything else is the gur run's input unchanged. UNAGI is then run
with identical settings (scripts/run_unagi.py gur_shuffled). If the shuffled run also yields many 'significant'
compounds and pathways, UNAGI's perturbation p-values do not by themselves show an ageing effect.
Output: <data>/unagi/gur_shuffled[_<seed>]/dataset.h5ad
"""
import sys
from pathlib import Path

import anndata as ad
import numpy as np

ROOT = Path.home() / "bmde521_data" / "unagi"
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
a = ad.read_h5ad(ROOT / "gur" / "dataset.h5ad")
donor_stage = a.obs.drop_duplicates("donor").set_index("donor")["stage"].astype(str)
perm = dict(zip(donor_stage.index, np.random.default_rng(seed).permutation(donor_stage.values)))
a.obs["stage_true"] = a.obs["stage"].astype(str)
a.obs["stage"] = a.obs["donor"].astype(str).map(perm).astype("category")
out = ROOT / ("gur_shuffled" + (f"_{seed}" if seed else ""))
out.mkdir(parents=True, exist_ok=True)
a.write_h5ad(out / "dataset.h5ad")
kept = (a.obs.drop_duplicates("donor").eval("stage == stage_true")).mean()
print(out, a.shape, "| donors per stage:", a.obs.drop_duplicates("donor").stage.value_counts().to_dict(),
      "| donors keeping their true stage:", round(float(kept), 2))
