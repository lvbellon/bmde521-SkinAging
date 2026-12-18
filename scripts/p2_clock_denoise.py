"""Phase 2: clock on denoised-but-uncorrected expression (docs/p2_clock_denoise_preregistration.md)."""
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import p2_clock_integration as ci  # noqa: E402
import p2_readouts as r1  # noqa: E402
from src import config  # noqa: E402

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

    t = time.time()
    b = ad.AnnData(a.X.astype(np.float32))
    sc.pp.normalize_total(b, target_sum=1e5)
    sc.pp.log1p(b)
    X = b.X.toarray()
    mu, sd = X.mean(0), X.std(0, ddof=1)
    sd[sd == 0] = 1
    Z = (X - mu) / sd
    del X
    from sklearn.decomposition import PCA
    pca = PCA(70, svd_solver="randomized", random_state=0).fit(Z)
    R = pca.inverse_transform(pca.transform(Z[gi]))                 # Gur cells only, reconstructed
    del Z
    L = np.clip(R * sd + mu, 0, None)                               # log1p per 1e5
    L = np.log1p(np.expm1(L) / 10.0)                                # -> log1p per 1e4 (as gpu_baselines)
    E = np.expm1(L) * 100.0                                         # -> per 1e6 (as p2_clock_cellanova)
    ci.log("denoise", f"{time.time() - t:.0f}s", "explained var", round(float(pca.explained_variance_ratio_.sum()), 3))

    S = pd.read_csv(OUT / "p2_clockcnova_person.csv", index_col=0).reindex(p.index)
    S["DENOISE"] = model.predict(ci.zscore(ci.person_matrix(E, person, p.index, gidx)))
    S.to_csv(OUT / "p2_clockdenoise_person.csv")

    rows = []
    for arm in ("RAW", "SCVI_s0", "CELLANOVA", "DENOISE"):
        for adj in (False, True):
            s = r1.adjust(S[arm], p) if adj else S[arm]
            rows.append(dict(arm=arm, adjusted=adj, **r1.tests(s, p, 1, arm)))
    A = pd.DataFrame(rows)
    A.to_csv(OUT / "p2_clockdenoise_arms.csv", index=False)
    w = p[p.group.isin(["young", "old"])]
    g = w.group.values
    yi, oi = np.where(g == "young")[0], np.where(g == "old")[0]
    rng = np.random.default_rng(1)
    boots = [np.r_[rng.choice(yi, len(yi)), rng.choice(oi, len(oi))] for _ in range(ci.N_BOOT)]
    drows = []
    for x, y in (("DENOISE", "RAW"), ("CELLANOVA", "DENOISE")):
        for adj in (False, True):
            sa = (r1.adjust(S[x], p) if adj else S[x])[w.index].values
            sb = (r1.adjust(S[y], p) if adj else S[y])[w.index].values
            bd = [r1.auc(sa[b_], g[b_]) - r1.auc(sb[b_], g[b_]) for b_ in boots]
            drows.append(dict(comparison=f"{x} - {y}", adjusted=adj, diff=r1.auc(sa, g) - r1.auc(sb, g),
                              ci_low=np.quantile(bd, .025), ci_high=np.quantile(bd, .975)))
    D = pd.DataFrame(drows)
    D.to_csv(OUT / "p2_clockdenoise_diff.csv", index=False)
    au = A[~A.adjusted].set_index("arm").auc
    if au["DENOISE"] >= au["CELLANOVA"] - 0.05:
        reading = "denoising explains the gain"
    elif au["DENOISE"] <= au["RAW"] + 0.05 and au["CELLANOVA"] - au["DENOISE"] >= 0.05:
        reading = "correction-specific"
    else:
        reading = "mixed"
    ci.log("\n" + A[["arm", "adjusted", "auc", "ci_low", "ci_high", "p"]].round(3).to_string()
           + "\n\n" + D.round(3).to_string() + "\n\nPRE-REGISTERED READING: " + reading)


if __name__ == "__main__":
    main()
