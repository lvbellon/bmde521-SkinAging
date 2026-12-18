"""Phase 2 G, step 2 (skin-main): MNN-style correction of Gur onto Skin Explorer fibroblasts with the anchors of
p2_scgala_anchors.py (arms mnn, scgala), then the shared Phase 2 evaluation. docs/p2_scgala_preregistration.md.

Correction: v = z_R[r] - z_Q[q] per anchor; each Gur cell gets the Gaussian-kernel mean of the vectors of its 50
nearest anchored Gur cells (one vector per anchored Gur cell = mean over its anchors); bandwidth = median of those
distances over all Gur cells. R is unchanged.
Output: results/tables/p2_scgala.csv, p2_scgala_diff.csv. Phase 2 only: no result enters the Dec 22 report.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402

from src import config, gur  # noqa: E402

GUR = "Gur_2022_external"
DATA = config.PROCESSED_DIR / "combined_hvg_gur_fibro.h5ad"
EMB = config.PROCESSED_DIR / "embeddings_gur_fibro"
ANC = config.PROCESSED_DIR / "scgala_anchors"
BASES = {"scVI": [f"fibro_scvi_seed{i}" for i in range(3)], "scCobra": [f"fibro_sccobra_s{i}" for i in range(3)]}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def correct(z, is_q, r, q, k=50):
    zr, zq = z[~is_q], z[is_q]
    uq = np.unique(q)
    vec = np.array([(zr[r[q == j]] - zq[j]).mean(0) for j in uq])        # one vector per anchored Gur cell
    nn = NearestNeighbors(n_neighbors=min(k, len(uq))).fit(zq[uq])
    dist, idx = nn.kneighbors(zq)
    h = np.median(dist)
    w = np.exp(-(dist / h) ** 2)
    w /= w.sum(1, keepdims=True)
    out = z.copy()
    out[is_q] = zq + (w[:, :, None] * vec[idx]).sum(1)
    return out, dict(anchors=len(r), gur_cells_anchored=len(uq), bandwidth=float(h))


def main():
    from p2_eval_common import evaluate
    a = ad.read_h5ad(DATA, backed="r")
    obs = gur.to_person_level(a.obs.copy())
    is_q = obs.dataset.astype(str).values == GUR
    embs, fams, info = {}, {}, []
    for base, members in BASES.items():
        for arm in ("base", "mnn", "scgala"):
            fams[f"{base} ({arm})"] = []
        for m in members:
            z = np.load(EMB / f"{m}.npy")
            assert (np.load(EMB / f"{m}.obs_names.npy") == obs.index.values).all()
            embs[f"{m}__base"] = z
            fams[f"{base} (base)"].append(f"{m}__base")
            for arm in ("mnn", "scgala"):
                f = np.load(ANC / f"{m}__{arm}.npz")
                zc, inf = correct(z, is_q, f["r"], f["q"])
                embs[f"{m}__{arm}"] = zc
                fams[f"{base} ({arm})"].append(f"{m}__{arm}")
                info.append(dict(embedding=m, arm=arm, seconds=float(f["seconds"]), **inf))
                log(m, arm, inf)
    pd.DataFrame(info).to_csv(config.TABLE_DIR / "p2_scgala_anchors_info.csv", index=False)
    pairs = [(f"{b} (scgala)", f"{b} ({x})") for b in BASES for x in ("mnn", "base")] + [(f"{b} (mnn)", f"{b} (base)") for b in BASES]
    t1, t2 = evaluate(obs, embs, fams, "scVI (base)", prefix="p2_scgala", extra_pairs=pairs)
    # pre-registered pairs: scGALA - MNN and scGALA - base within each base method (paired over people)
    log("\n" + t1.round(3).to_string() + "\n\n" + t2.round(3).to_string())


if __name__ == "__main__":
    main()
