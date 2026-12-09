"""Amendment 2 (2026-12-09): age-mix reweighting for plain scVI.

Idea (domain-adaptation theory, Zhao et al. 2019): when datasets (domains) have different age mixes, a batch-invariant
latent is pushed to drop age. Reweighting cells so every dataset has the same age mix removes that pressure, without any
age loss in the model.

| Step | How |
|---|---|
| Eligible cells | Skin Explorer, split == "train", known age, not the tumour-adjacent Ji / Boothby (never Gur, never test donors) |
| Age bins | child (< 18), young (18-39), middle (40-59), old (>= 60) |
| Target mix | pooled share of eligible cells in each bin |
| Weight | within each dataset: target share (renormalised over the bins the dataset has) / the dataset's own share; clipped to [0.2, 5] |
| Reweighting | eligible cells of each dataset are redrawn with replacement, same number, probability ~ weight; other cells kept once |
| Control | the same redraw with equal weights ("resample"), to separate the effect of redrawing from the effect of the weights |
| Model | plain scVI, unchanged settings (src/gpu_baselines.run_scvi); latent for every ORIGINAL cell |

Datasets with one age bin cannot change their mix (no support); this is a stated limit of the method.
Output: embeddings_gur/scvi_reweight_s{k}.npy and scvi_resample_s{k}.npy (k = 0, 1, 2), weights table.
Usage: python scripts/run_age_reweight.py [--smoke] [--seeds 0 1 2] [--modes reweight resample]
"""
import argparse
import importlib.util
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config  # noqa: E402
from src import gpu_baselines as gb  # noqa: E402

_spec = importlib.util.spec_from_file_location("rge", Path(__file__).with_name("run_gur_external.py"))
rge = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rge)

GUR = "Gur_2022_external"
EXCLUDE = ("Ji_Khavari_Cell_2020", "Boothby_Rosenblum_Nature_2021")   # tumour-adjacent, as in the age module
BINS = [-1, 17.999, 39.999, 59.999, 200]
LABELS = ["child", "young", "middle", "old"]
CLIP = (0.2, 5.0)


def weights(obs):
    elig = ((obs.dataset.astype(str) != GUR) & (obs.split.astype(str) == "train")
            & ~obs.dataset.astype(str).isin(EXCLUDE) & obs.age_used.notna()).values
    b = pd.cut(obs.age_used.astype(float), BINS, labels=LABELS).astype(str).values
    target = pd.Series(b[elig]).value_counts(normalize=True)
    w = np.ones(len(obs))
    rows = []
    ds = obs.dataset.astype(str).values
    for d in np.unique(ds[elig]):
        m = elig & (ds == d)
        own = pd.Series(b[m]).value_counts(normalize=True)
        t = target.reindex(own.index)
        t = t / t.sum()
        wd = (t / own).clip(*CLIP)
        w[m] = wd.reindex(b[m]).values
        for k in own.index:
            rows.append(dict(dataset=d, bin=k, own_share=own[k], target_share=t[k], weight=wd[k],
                             cells=int((b[m] == k).sum())))
    return elig, w, pd.DataFrame(rows), target


def redraw(obs, elig, w, rng):
    ds = obs.dataset.astype(str).values
    idx = [np.flatnonzero(~elig)]
    for d in np.unique(ds[elig]):
        m = np.flatnonzero(elig & (ds == d))
        p = w[m] / w[m].sum()
        idx.append(rng.choice(m, size=len(m), replace=True, p=p))
    return np.sort(np.concatenate(idx))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--modes", nargs="*", default=["reweight", "resample"])
    args = ap.parse_args()
    adata = ad.read_h5ad(rge.DATA)
    adata.X = adata.X.tocsr()
    elig, w, tab, target = weights(adata.obs)
    print("target mix:", target.round(3).to_dict(), flush=True)
    print(tab.round(3).to_string(), flush=True)
    if not args.smoke:
        tab.to_csv(config.TABLE_DIR / "age_reweight_weights.csv", index=False)
    for mode in args.modes:
        for k in args.seeds:
            t = time.time()
            rng = np.random.default_rng(1000 + k)
            idx = redraw(adata.obs, elig, w if mode == "reweight" else np.ones(len(w)), rng)
            train = adata[idx].copy()
            train.obs_names_make_unique()
            z_train, model = gb.run_scvi(train, seed=config.SEED + k, smoke=args.smoke)
            a = adata.copy()
            model.__class__.setup_anndata(a, batch_key=gb.BATCH_KEY)
            z = model.get_latent_representation(adata=a)
            uniq = len(np.unique(idx[elig[idx]]))
            name = f"scvi_{mode}_s{k}" + ("_smoke" if args.smoke else "")
            rge.save(name, z, adata.obs_names, {"seed": config.SEED + k, "mode": mode,
                                                "epochs": int(len(model.history["elbo_train"])),
                                                "eligible_unique_cells_drawn": int(uniq),
                                                "eligible_cells": int(elig.sum())})
            print(time.strftime("%H:%M:%S"), f"{name}: {time.time() - t:.0f}s, unique eligible cells drawn "
                  f"{uniq}/{int(elig.sum())}", flush=True)


if __name__ == "__main__":
    main()
