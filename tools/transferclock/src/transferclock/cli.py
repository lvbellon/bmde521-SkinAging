"""transferclock command line.

  transferclock run --target cells.h5ad --person-col donor --out results/ \
      --gtex-gct whole_blood.gct.gz --gtex-pheno SubjectPhenotypesDS.txt [--age-col age --sex-col sex]

Without --age-col the tool only scores people (label-free). With ages it also runs the person-level test.
Defaults are the configuration frozen on OneK1K (gene filter 5 %, ridge, quantile standardisation).
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import __version__
from .core import SourceClock, detected, person_test, pseudobulk, residualise
from .gtex import read_gtex


def _load_target(a):
    adata = ad.read_h5ad(a.target, backed="r")
    mask = np.ones(adata.n_obs, bool)
    for cond in a.subset or []:
        col, val = cond.split("=", 1)
        mask &= adata.obs[col].astype(str).values == val
    if not mask.any():
        sys.exit("no cells left after --subset")
    sub = adata[np.where(mask)[0]].to_memory()
    X = sub.layers[a.layer] if a.layer else sub.X
    if X is None:
        sys.exit("expression matrix is empty: pass --layer with raw counts")
    X = sp.csr_matrix(X)
    if X.nnz and not np.allclose(X.data[:10000], np.round(X.data[:10000])):
        sys.exit("target matrix is not integer counts: pass --layer with raw counts")
    genes = sub.var[a.gene_col].astype(str).values if a.gene_col else sub.var_names.astype(str).values
    return sub, X, genes


def _load_source(a):
    if a.gtex_gct:
        src, meta = read_gtex(a.gtex_gct, a.gtex_pheno)
        return src, meta.age.values
    src = pd.read_csv(a.source_counts, index_col=0)
    ages = pd.read_csv(a.source_ages, index_col=0).iloc[:, 0].reindex(src.index)
    if ages.isna().any():
        sys.exit("source ages missing for some samples")
    return src, ages.values


def cmd_run(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sub, X, genes = _load_target(a)
    person = sub.obs[a.person_col].astype(str).values
    pb, cov = pseudobulk(X, person, genes)
    print(f"target: {X.shape[0]} cells, {len(pb)} people")

    if a.load_clock:
        clock = pickle.loads(Path(a.load_clock).read_bytes())
    else:
        src, ages = _load_source(a)
        clock = SourceClock(model=a.model, top_genes=a.top_genes).fit(src, ages, detected(X, genes, a.threshold))
        if a.save_clock:
            Path(a.save_clock).write_bytes(pickle.dumps(clock))
    print(f"clock genes: {len(clock.genes)}")

    score = clock.transfer(pb, standardise=a.standardise)
    covs = pd.DataFrame({"log_n_cells": np.log(cov.n_cells.values), "log_med_umi": np.log1p(cov.med_umi.values)},
                        index=pb.index)
    res = pd.DataFrame({"score": score, "score_adjusted": residualise(score, covs)}, index=pb.index)
    res = res.join(cov)
    if a.age_col:
        per = sub.obs.groupby(a.person_col, observed=True).agg(
            age=(a.age_col, "first"), **({"sex": (a.sex_col, "first")} if a.sex_col else {}))
        per.index = per.index.astype(str)
        res = res.join(per)
        res["age"] = pd.to_numeric(res["age"], errors="coerce")
        sex = res["sex"].astype(str).values if a.sex_col else np.array(["all"] * len(res))
        ok = res["age"].notna().values
        for col, name in (("score", "test.csv"), ("score_adjusted", "test_adjusted.csv")):
            t = person_test(res[col].values[ok], res["age"].values[ok], sex[ok], young_max=a.young_max,
                            old_min=a.old_min, n_perm=a.n_perm, n_boot=a.n_boot)
            t.to_csv(out / name, index=False)
        print(pd.read_csv(out / "test.csv").round(3).to_string(index=False))
    res.index.name = "person"
    res.to_csv(out / "scores.csv")
    (out / "config.json").write_text(json.dumps(dict(
        version=__version__, threshold=a.threshold, model=a.model, standardise=a.standardise,
        top_genes=a.top_genes, n_clock_genes=len(clock.genes), n_people=len(pb), subset=a.subset), indent=1))
    print(f"wrote {out}/scores.csv")


def main(argv=None):
    p = argparse.ArgumentParser(prog="transferclock", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=__version__)
    sp_ = p.add_subparsers(dest="cmd", required=True)
    r = sp_.add_parser("run", help="score people in a single-cell cohort (and test against age if given)")
    t = r.add_argument_group("target (single-cell, raw counts)")
    t.add_argument("--target", required=True, help=".h5ad with raw counts")
    t.add_argument("--person-col", required=True)
    t.add_argument("--age-col")
    t.add_argument("--sex-col")
    t.add_argument("--gene-col", help="var column with gene symbols (default: var_names)")
    t.add_argument("--layer", help="layer with raw counts (default: X)")
    t.add_argument("--subset", action="append", metavar="COL=VALUE", help="keep cells with obs[COL] == VALUE")
    s = r.add_argument_group("source (bulk, with ages)")
    s.add_argument("--gtex-gct")
    s.add_argument("--gtex-pheno")
    s.add_argument("--source-counts", help="CSV samples x gene symbols (counts)")
    s.add_argument("--source-ages", help="CSV sample -> age")
    s.add_argument("--load-clock", help="pickled clock from --save-clock")
    s.add_argument("--save-clock")
    m = r.add_argument_group("method (defaults = frozen configuration)")
    m.add_argument("--threshold", type=float, default=0.05)
    m.add_argument("--model", choices=["ridge", "enet"], default="ridge")
    m.add_argument("--standardise", choices=["quantile", "z", "none"], default="quantile")
    m.add_argument("--top-genes", type=int, default=5000)
    m.add_argument("--young-max", type=float, default=40)
    m.add_argument("--old-min", type=float, default=60)
    m.add_argument("--n-perm", type=int, default=2000)
    m.add_argument("--n-boot", type=int, default=2000)
    r.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.cmd == "run":
        if not (a.load_clock or a.gtex_gct or (a.source_counts and a.source_ages)):
            p.error("give a source: --gtex-gct + --gtex-pheno, --source-counts + --source-ages, or --load-clock")
        if a.gtex_gct and not a.gtex_pheno:
            p.error("--gtex-gct needs --gtex-pheno")
        cmd_run(a)


if __name__ == "__main__":
    main()
