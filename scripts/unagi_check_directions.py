"""Why UNAGI's gene directions ("idrem_suggestion") disagree with the plain Gur data for CTSK, MMP2, DCN (2026-12-03).
Run with the UNAGI environment: ~/.venvs/unagi/bin/python scripts/unagi_check_directions.py [run]

| Output table (results/tables/) | Content |
|---|---|
| unagi_<run>_tracks.csv | each iDREM path (cluster at stage 0 -> 1 -> 2): cells, donors, main fibroblast subtypes, iDREM tendency per gene |
| unagi_<run>_direction_check.csv | per gene: UNAGI's weighted tendency vs donor-level Spearman with age, overall and inside each subtype |

UNAGI's direction for a gene = iDREM tendency ((fitted stage 2 - stage 0) / 2) per path, averaged with the paths' cell
shares (normalize_analysis_perturbation.getTendencyDict). Here the weights are approximated by cells per path.
"""
import json
import os
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

RUN = sys.argv[1] if len(sys.argv) > 1 else "gur"
D = Path.home() / "bmde521_data" / "unagi" / RUN / f"{RUN}_4"
TABLES = Path(__file__).resolve().parents[1] / "results" / "tables"
GENES = ["CTSK", "MMP2", "DCN", "ADH1B", "DPP4", "PLA2G2A", "NFKBIA", "TCF4", "NTRK2"]
SUBTYPES = ["A1", "A3", "A4", "B4", "C1"]

a = ad.read_h5ad(D / "dataset.h5ad")
o = a.obs.copy()
o["leiden"], o["stage"] = o.leiden.astype(str), o.stage.astype(str)
var = list(a.var.index)
genes = [g for g in GENES if g in var]
X = a[:, genes].X
ex = pd.DataFrame(X.toarray() if hasattr(X, "toarray") else np.asarray(X), columns=genes, index=o.index)

rows, tend = [], {}
for f in sorted(p for p in os.listdir(D / "idrem") if p[0] != "."):
    path = f.split(".")[0].split("-")
    m = pd.Series(False, index=o.index)
    for st, cl in enumerate(path):
        m |= (o.stage == str(st)) & o.leiden.isin(cl.split("n"))
    s = (D / "idrem" / f / "DREM.json").read_text()
    t = np.array(json.loads(s[5:-2] + "]", strict=False)[8])
    assert [g.upper() for g in t[1:, 0]] == [g.upper() for g in var], "iDREM gene order differs from the data"
    idx = [var.index(g) + 1 for g in genes]
    tend[f.split(".")[0]] = (t[idx, -1].astype(float) - t[idx, 1].astype(float)) / (len(path) - 1)
    sub = o[m]
    rows.append(dict(track=f.split(".")[0], cells=int(m.sum()), donors=sub.donor.nunique(),
                     subtypes=sub["name.simple"].value_counts(normalize=True).head(3).round(2).to_dict()))
tracks = pd.DataFrame(rows).set_index("track").join(pd.DataFrame(tend, index=genes).T.round(3))
tracks.to_csv(TABLES / f"unagi_{RUN}_tracks.csv")
covered = sum(r["cells"] for r in rows)
print(tracks.to_string(), f"\ncells in any path: {covered} of {len(o)} ({covered / len(o):.0%})")

w = tracks.cells / tracks.cells.sum()
out = pd.DataFrame({"unagi_tendency": tracks[genes].mul(w, axis=0).sum()})


def donor_rho(mask):
    d = ex[mask].groupby(o.donor[mask], observed=True).mean()
    n = o[mask].donor.value_counts()
    d = d[n.reindex(d.index) >= 10].join(o[mask].groupby("donor", observed=True).age.first())
    return {g: spearmanr(d.age, d[g]) for g in genes}, len(d)


r, n = donor_rho(pd.Series(True, index=o.index))
out[f"rho_all ({n} donors)"] = [round(r[g][0], 2) for g in genes]
out["p_all"] = [round(r[g][1], 3) for g in genes]
for s in SUBTYPES:
    r, n = donor_rho(o["name.simple"] == s)
    out[f"rho_{s} ({n})"] = [round(r[g][0], 2) for g in genes]
out.to_csv(TABLES / f"unagi_{RUN}_direction_check.csv")
print(out.round(3).to_string())
