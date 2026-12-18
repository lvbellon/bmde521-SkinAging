"""Phase 2: GTEx clock on CellANOVA-corrected Gur expression (docs/p2_clock_cellanova_preregistration.md)."""
import json
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import p2_clock_integration as ci  # noqa: E402
import p2_readouts as r1  # noqa: E402
from src import config  # noqa: E402
from src import gpu_baselines as gb  # noqa: E402

OUT = r1.OUT


def main():
    a = ad.read_h5ad(config.GUR_DATA)
    a.X = sp.csr_matrix(a.X)
    gi = np.where(a.obs.dataset.astype(str).values == ci.GUR_BATCH)[0]
    full = r1.gur()
    p = r1.people_table(full)
    person = full.obs.person.reindex(a.obs_names[gi].str.replace("^gur_", "", regex=True)).astype(str).values
    det = np.asarray((a.X[gi] > 0).mean(0)).ravel()
    cpm_g, _ = r1.gtex("sun_exposed")
    gg = set(a.var_names[det >= 0.10])
    genes = [g for g in cpm_g.index[cpm_g.mean(1) >= 1] if g in gg]
    assert len(genes) == 264, len(genes)
    gidx = np.array([a.var_names.get_loc(g) for g in genes])
    model, info = ci.fit_clock(genes)
    ci.log("clock", info)

    pool = json.loads((config.PROCESSED_DIR / "embeddings_gur" / "cellanova_d10.json").read_text())["control_pool"]
    t = time.time()
    _, _, den = gb.run_cellanova(a, n_pcs=10, control_pool=pool, return_denoised=True, denoised_lognorm=True)
    ci.log("CellANOVA", f"{time.time() - t:.0f}s", np.shape(den))
    E = np.expm1(np.asarray(den)[gi]) * 100.0                       # counts per 1e4 -> per 1e6
    del den
    S = pd.read_csv(OUT / "p2_clockint_person.csv", index_col=0).reindex(p.index)
    S["CELLANOVA"] = model.predict(ci.zscore(ci.person_matrix(E, person, p.index, gidx)))
    S.to_csv(OUT / "p2_clockcnova_person.csv")

    rows = []
    for arm in ("RAW", "SCVI_s0", "CELLANOVA"):
        for adj in (False, True):
            s = r1.adjust(S[arm], p) if adj else S[arm]
            rows.append(dict(arm=arm, adjusted=adj, **r1.tests(s, p, 1, arm)))
    A = pd.DataFrame(rows)
    A.to_csv(OUT / "p2_clockcnova_arms.csv", index=False)
    w = p[p.group.isin(["young", "old"])]
    g = w.group.values
    yi, oi = np.where(g == "young")[0], np.where(g == "old")[0]
    rng = np.random.default_rng(1)
    boots = [np.r_[rng.choice(yi, len(yi)), rng.choice(oi, len(oi))] for _ in range(ci.N_BOOT)]
    drows = []
    for a_, b_ in (("CELLANOVA", "RAW"), ("CELLANOVA", "SCVI_s0")):
        for adj in (False, True):
            sa = (r1.adjust(S[a_], p) if adj else S[a_])[w.index].values
            sb = (r1.adjust(S[b_], p) if adj else S[b_])[w.index].values
            bd = [r1.auc(sa[b], g[b]) - r1.auc(sb[b], g[b]) for b in boots]
            drows.append(dict(comparison=f"{a_} - {b_}", adjusted=adj, diff=r1.auc(sa, g) - r1.auc(sb, g),
                              ci_low=np.quantile(bd, .025), ci_high=np.quantile(bd, .975)))
    D = pd.DataFrame(drows)
    D.to_csv(OUT / "p2_clockcnova_diff.csv", index=False)
    ci.log("\n" + A[["arm", "adjusted", "auc", "ci_low", "ci_high", "p", "spearman"]].round(3).to_string()
           + "\n\n" + D.round(3).to_string())


if __name__ == "__main__":
    main()
