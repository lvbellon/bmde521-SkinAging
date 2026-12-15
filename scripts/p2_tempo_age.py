"""Phase 2 T: TEMPO with GTEx age decades as time points (docs/p2_tempo_preregistration.md, written before this ran).

Runs in ~/.venvs/dinglab_tools (tempo-sc). Output: results/tables/p2_tempo_history.csv (one row per tissue x stratum x
run x beam step; run = "real" or "perm<k>") and p2_tempo_summary.csv. Usage: python scripts/p2_tempo_age.py
"""
import gzip
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

G = Path.home() / "bmde521_data" / "external" / "gtex"
OUT = Path(__file__).resolve().parents[1] / "results" / "tables"
TISSUES = {"sun_exposed": "gene_reads_2017-06-05_v8_skin_sun_exposed_lower_leg.gct.gz",
           "not_sun_exposed": "gene_reads_2017-06-05_v8_skin_not_sun_exposed_suprapubic.gct.gz"}
DECADES = ["20-29", "30-39", "40-49", "50-59", "60-69", "70-79"]
N_PERM = 20


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load(tissue):
    with gzip.open(G / TISSUES[tissue], "rt") as f:
        f.readline(); f.readline()
        df = pd.read_csv(f, sep="\t", index_col=1)
    df = df.drop(columns=[c for c in ("id", "Description") if c in df.columns])
    df = df[~df.index.duplicated()]
    cpm = df / df.sum(0) * 1e6
    subj = pd.read_csv(G / "GTEx_Analysis_v8_Annotations_SubjectPhenotypesDS.txt", sep="\t", index_col=0)
    people = ["-".join(c.split("-")[:2]) for c in cpm.columns]
    meta = subj.loc[people, ["SEX", "AGE"]].set_axis(cpm.columns)
    meta["sex"] = meta.SEX.map({1: "male", 2: "female"})
    keep = cpm.mean(1) >= 1
    x = np.log1p(cpm[keep]).T                      # people x genes
    top = x.var(0).sort_values(ascending=False).index[:2000]
    return x[top], meta


def profiles(x, decade):
    return np.vstack([x[decade.values == d].mean(0).values for d in DECADES]).astype(np.float32)


def run(prof, seed=1234):
    from tempo_sc import TEMPO_Selector
    sel = TEMPO_Selector(seed=seed, max_ref=5, beam_width=32)
    S, _, hist = sel.fit(ad.AnnData(prof), verbose=False)
    return S, hist


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for tissue in TISSUES:
        x, meta = load(tissue)
        for stratum in ("female", "male", "all"):
            m = meta if stratum == "all" else meta[meta.sex == stratum]
            xs = x.loc[m.index]
            n = m.AGE.value_counts().reindex(DECADES).fillna(0).astype(int)
            log(tissue, stratum, "people per decade", n.to_dict())
            runs = [("real", m.AGE)]
            for k in range(N_PERM):
                rng = np.random.default_rng(k)
                perm = m.AGE.copy()
                for s in m.sex.unique():                     # permute within sex
                    i = np.where(m.sex.values == s)[0]
                    perm.iloc[i] = rng.permutation(perm.values[i])
                runs.append((f"perm{k}", perm))
            for name, dec in runs:
                S, hist = run(profiles(xs, dec))
                for h in hist:
                    rows.append(dict(tissue=tissue, stratum=stratum, run=name, step=h["step"],
                                     selected=" ".join(DECADES[t] for t in h["S"]), added=DECADES[h["added_t"]],
                                     VAL_MAE=h["VAL_MAE"], VAL_R2=h["VAL_R2"], TRAIN_MAE=h["TRAIN_MAE"],
                                     n_people=len(m)))
                if name == "real":
                    log(tissue, stratum, "real order:", [DECADES[t] for t in hist[-1]["S"]])
            pd.DataFrame(rows).to_csv(OUT / "p2_tempo_history.csv", index=False)

    h = pd.DataFrame(rows)
    summ = []
    for (t, s), g in h.groupby(["tissue", "stratum"]):
        steps = sorted(g.step.unique())
        two = steps[1] if len(steps) > 1 else steps[0]
        real = g[(g.run == "real") & (g.step == two)].iloc[0]
        null = g[(g.run != "real") & (g.step == two)].VAL_MAE.values
        summ.append(dict(tissue=t, stratum=s, first_two=real.selected, val_mae_2=real.VAL_MAE,
                         null_q05=np.quantile(null, .05), null_median=np.median(null),
                         beyond_noise=bool(real.VAL_MAE < np.quantile(null, .05)),
                         old_in_first_two=any(d in real.selected for d in ("60-69", "70-79"))))
    pd.DataFrame(summ).to_csv(OUT / "p2_tempo_summary.csv", index=False)
    log("\n" + pd.DataFrame(summ).to_string())


if __name__ == "__main__":
    sys.exit(main())
