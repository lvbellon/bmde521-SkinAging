"""Phase 2 M, step 2 (scSemiProfiler env, ~/.venvs/ssp; PYTHONPATH = scSemiProfiler checkout): generate the same 50
GTEx women as Amendment 5 from 4 Skin Explorer references. docs/p2_ssp_multiref_preregistration.md.
Only change vs scripts/run_semiprofiler_gtex.py: references, re-centring source, nearest-reference assignment.
Output: ~/bmde521_data/semiprofiler/gtex_fibro_multiref/ (scSemiProfiler project), targets.csv, assignment.csv.
"""
import os
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

DATA = Path.home() / "bmde521_data"
GT = DATA / "external" / "gtex"
OUT = DATA / "semiprofiler"
M = OUT / "multiref"
NAME = "gtex_fibro_multiref"


def norm1e4(X):
    s = X.sum(axis=1)
    s[s == 0] = 1
    return X / s[:, None] * 1e4


def main():
    os.chdir(OUT)
    import scSemiProfiler as semi
    import scvi.model._utils as su
    _orig = su.parse_use_gpu_arg
    su.parse_use_gpu_arg = lambda use_gpu=None, return_device=True: _orig(False if use_gpu == "cpu" else use_gpu,
                                                                          return_device=return_device)
    genes = list(ad.read_h5ad(OUT / "gtex_fibro_bulk.h5ad").var_names.astype(str))     # same 1,985 genes
    tg = pd.read_csv(OUT / "gtex_fibro" / "targets.csv")                               # same 50 GTEx women
    refs = pd.read_csv(M / "refs.csv", index_col=0)
    ref_pb = pd.read_csv(M / "ref_pb.csv", index_col=0)[genes]
    center = pd.read_csv(M / "center.csv", index_col=0).iloc[:, 0][genes]

    X = pd.read_csv(GT / "gene_reads_2017-06-05_v8_cells_cultured_fibroblasts.gct.gz", sep="\t", skiprows=2)
    X = X.drop(columns=["id", "Name"]).groupby("Description").sum().T
    gx = pd.DataFrame(norm1e4(X.loc[tg["sample"]].values.astype(float)), index=tg["sample"], columns=X.columns)[genes]
    lg = np.log1p(gx)
    lg = lg - lg.mean(0) + center                          # platform re-centring to Skin Explorer (no Gur)
    tgt = np.expm1(lg).clip(lower=0)

    # nearest reference in bulk space
    D = np.linalg.norm(np.log1p(tgt.values)[:, None, :] - np.log1p(ref_pb.values)[None], axis=2)
    tg["reference"] = ref_pb.index.values[D.argmin(1)]
    tg["reference_group"] = refs.loc[tg.reference, "group"].values
    print(pd.crosstab(tg.group, tg.reference_group), flush=True)

    ids = [f"ref{i}" for i in range(len(ref_pb))]          # short sample ids (donor keys contain '|')
    idmap = dict(zip(ref_pb.index, ids))
    bulk = ad.AnnData(np.vstack([ref_pb.values, tgt.values]).astype(np.float32),
                      obs=pd.DataFrame({"sample_ids": ids + list(tg["sample"])}), var=pd.DataFrame(index=genes))
    bulk.obs.index = bulk.obs.index.astype(str)
    if not Path(NAME).exists():
        bulk.write_h5ad(f"{NAME}_bulk.h5ad")
        semi.initsetup(NAME, f"{NAME}_bulk.h5ad", logged=False, normed=True, geneselection=False, batch=1)
        rc = sp.load_npz(M / "ref_counts.npz").toarray().astype(np.float32)
        ro = pd.read_csv(M / "ref_obs.csv", index_col=0)
        ro["sample_ids"] = ro.sample_ids.map(idmap)
        rs = ad.AnnData(rc, obs=ro, var=pd.DataFrame(index=genes))
        rs.write_h5ad(f"{NAME}/representative_sc.h5ad")
        semi.scprocess(name=NAME, singlecell=f"{NAME}/representative_sc.h5ad", normed=True, logged=False,
                       cellfilter=False, threshold=1e-3, geneset=True, weight=0.5, k=15)
    tg["reference_id"] = tg.reference.map(idmap)
    tg.to_csv(f"{NAME}/targets.csv", index=False)
    pd.Series(idmap).to_csv(f"{NAME}/ref_ids.csv")
    for i, (s, r) in enumerate(zip(tg["sample"], tg.reference_id), start=1):
        if Path(f"{NAME}/inferreddata/{r}_to_{s}.npy").exists():
            continue
        t = time.time()
        semi.tgtinfer(name=NAME, representative=r, target=s, bulktype="real", device="cpu")
        print(f"TARGET {i}/{len(tg)} {s} from {r} done in {time.time() - t:.0f}s", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
