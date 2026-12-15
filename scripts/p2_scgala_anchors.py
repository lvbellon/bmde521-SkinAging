"""Phase 2 G, step 1 (runs in ~/.venvs/scgala): anchors between Skin Explorer fibroblasts (R) and Gur (Q) in a base
embedding, with scGALA (arm scgala) or its initial MNN only (arm mnn). docs/p2_scgala_preregistration.md. 2026-12-15.

Output: <data>/processed/scgala_anchors/<base>__<arm>.npz with arrays r, q (row indices into R and Q) and the
R / Q cell names. Usage: python scripts/p2_scgala_anchors.py <base> [<base> ...] | smoke
Phase 2 only: no result enters the Dec 22 report.
"""
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np

DATA = Path.home() / "bmde521_data" / "processed"
EMB = DATA / "embeddings_gur_fibro"
OUT = DATA / "scgala_anchors"
GUR = "Gur_2022_external"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def anchors(zr, zq, only_mnn, root):
    from scGALA import get_alignments
    std = lambda z: (z - z.mean(0)) / (z.std(0) + 1e-8)          # noqa: E731
    l2 = lambda z: z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-8)  # noqa: E731
    a1, a2 = ad.AnnData(std(zr).astype(np.float32)), ad.AnnData(std(zq).astype(np.float32))
    m = get_alignments(adata1=a1, adata2=a2, k=20, transformed=True, transformed_datas=[l2(zr), l2(zq)],
                       only_mnn=only_mnn, default_root_dir=str(root), devices=1)
    r, q = np.nonzero(np.asarray(m))
    return r, q


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "smoke":                       # random numbers only (pre-registration allows this)
        rng = np.random.default_rng(0)
        zr, zq = rng.normal(size=(800, 10)), rng.normal(size=(600, 10)) + 0.5
        for only in (True, False):
            t = time.time()
            r, q = anchors(zr, zq, only, OUT / "logs_smoke")
            log("smoke only_mnn", only, "anchors", len(r), f"{time.time() - t:.0f}s")
        return
    obs = ad.read_h5ad(DATA / "combined_hvg_gur_fibro.h5ad", backed="r").obs
    is_q = obs.dataset.astype(str).values == GUR
    for base in sys.argv[1:]:
        z = np.load(EMB / f"{base}.npy")
        names = np.load(EMB / f"{base}.obs_names.npy")
        assert (names == obs.index.values).all()
        for arm, only in (("mnn", True), ("scgala", False)):
            f = OUT / f"{base}__{arm}.npz"
            if f.exists():
                continue
            t = time.time()
            r, q = anchors(z[~is_q], z[is_q], only, OUT / f"logs_{base}_{arm}")
            np.savez(f, r=r, q=q, r_names=names[~is_q], q_names=names[is_q], seconds=time.time() - t)
            log(base, arm, "anchors", len(r), "R cells", len(np.unique(r)), "Q cells", len(np.unique(q)),
                f"{time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
