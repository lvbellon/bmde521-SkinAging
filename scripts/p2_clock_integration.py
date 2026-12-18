"""Phase 2: GTEx clock before vs after scVI integration (I) and leave-one-out of the R1 clock AUC (L).
docs/p2_clock_integration_preregistration.md. Usage: python scripts/p2_clock_integration.py [L|I|all]
Output: results/tables/p2_clockint_{loo,loo_summary,arms,diff}.csv
"""
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import spearmanr
from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import KFold, cross_val_predict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import p2_readouts as r1  # noqa: E402
from src import config  # noqa: E402
from src import gpu_baselines as gb  # noqa: E402

H, OUT = r1.H, r1.OUT
GUR_BATCH, REF_BATCH = "Gur_2022_external", "Dunlap_Rao_JCIInsight_2022"
N_PERM, N_BOOT = 10000, 4000


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fit_clock(genes):
    cpm_g, age = r1.gtex("sun_exposed")
    Xg = np.log1p(cpm_g.loc[genes].T.values)
    Xg = (Xg - Xg.mean(0)) / (Xg.std(0) + 1e-8)
    mk = lambda: ElasticNetCV(l1_ratio=0.5, cv=5, alphas=50, max_iter=5000, n_jobs=-1, random_state=0)  # noqa: E731
    cv = cross_val_predict(mk(), Xg, age, cv=KFold(5, shuffle=True, random_state=0))
    m = mk().fit(Xg, age)
    return m, dict(genes=len(genes), nonzero=int((m.coef_ != 0).sum()), cv_spearman=spearmanr(cv, age)[0])


def zscore(M):
    return (M - M.mean(0)) / (M.std(0) + 1e-8)


def perm_p(s, grp, rng):
    obs = r1.auc(s, grp)
    null = np.array([r1.auc(s, rng.permutation(grp)) for _ in range(N_PERM)])
    return obs, ((null >= obs - 1e-12).sum() + 1) / (N_PERM + 1)


# ------------------------------------------------------------------ L: leave-one-out on R1
def run_loo():
    a = r1.gur()
    p = r1.people_table(a)
    cpm_g, _ = r1.gtex("sun_exposed")
    det = np.asarray((a.X > 0).mean(0)).ravel()
    gg = set(a.var_names[det >= 0.10])
    genes = [g for g in cpm_g.index[cpm_g.mean(1) >= 1] if g in gg]
    model, info = fit_clock(genes)
    ag = a[:, genes]
    M = pd.DataFrame(0.0, index=p.index, columns=genes)
    for per, idx in ag.obs.groupby("person").indices.items():
        M.loc[per] = np.asarray(ag.X[idx].sum(0)).ravel()
    lib = pd.Series(np.asarray(a.X.sum(1)).ravel()).groupby(a.obs.person.values).sum().reindex(p.index)
    L = np.log1p(M.values / lib.values[:, None] * 1e6)
    full = pd.Series(model.predict(zscore(L)), index=p.index)
    t_full = r1.tests(full, p, 1, "R1 full")
    log("L clock genes", info, "full AUC", round(t_full["auc"], 3), "(reported 0.824)")
    rng = np.random.default_rng(0)
    rows = []
    for drop in p.index[p.group.isin(["young", "old"])]:
        keep = p.index != drop
        pk = p[keep]
        s = pd.Series(model.predict(zscore(L[keep])), index=pk.index)
        sa = r1.adjust(s, pk)
        w = pk[pk.group.isin(["young", "old"])]
        a_, p_ = perm_p(s[w.index].values, w.group.values, rng)
        aa, pa = perm_p(sa[w.index].values, w.group.values, rng)
        rows.append(dict(dropped=drop, dropped_group=p.group[drop], dropped_age=p.age[drop], auc=a_, p=p_,
                         auc_adjusted=aa, p_adjusted=pa))
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "p2_clockint_loo.csv", index=False)
    S = []
    for col in ("auc", "auc_adjusted"):
        i = D[col].idxmin()
        S.append(dict(score=col, full=t_full["auc"] if col == "auc" else np.nan, min=D[col].min(),
                      median=D[col].median(), max=D[col].max(), min_dropped=D.dropped[i],
                      min_dropped_group=D.dropped_group[i], p_at_min=D[col.replace("auc", "p")][i]))
    S = pd.DataFrame(S)
    S.to_csv(OUT / "p2_clockint_loo_summary.csv", index=False)
    log("\n" + S.round(3).to_string())


# ------------------------------------------------------------------ I: before vs after scVI
def person_matrix(E, person, people, genes_idx):
    """E: cells x 3000 per-cell CPM (dense or sparse). Mean over cells per person, clock genes, log1p."""
    rows = []
    for per in people:
        i = np.where(person == per)[0]
        rows.append(np.asarray(E[i][:, genes_idx].mean(0)).ravel())
    return np.log1p(np.vstack(rows))


def run_integration():
    a = ad.read_h5ad(config.GUR_DATA)
    a.X = sp.csr_matrix(a.X)
    gi = np.where(a.obs.dataset.astype(str).values == GUR_BATCH)[0]
    full = r1.gur()
    p = r1.people_table(full)
    person = full.obs.person.reindex(a.obs_names[gi].str.replace("^gur_", "", regex=True)).astype(str).values
    assert not pd.isna(person).any() and len(set(person)) == len(p)
    Xg = a.X[gi]
    det = np.asarray((Xg > 0).mean(0)).ravel()
    cpm_g, _ = r1.gtex("sun_exposed")
    gg = set(a.var_names[det >= 0.10])
    genes = [g for g in cpm_g.index[cpm_g.mean(1) >= 1] if g in gg]
    gidx = np.array([a.var_names.get_loc(g) for g in genes])
    model, info = fit_clock(genes)
    log("I clock", info)
    pd.DataFrame([info]).to_csv(OUT / "p2_clockint_clock.csv", index=False)

    lib = np.asarray(Xg.sum(1)).ravel()
    raw = sp.diags(1e6 / np.maximum(lib, 1)) @ Xg
    scores = {"RAW": model.predict(zscore(person_matrix(raw.tocsr(), person, p.index, gidx)))}
    for seed in (0, 1, 2):
        t = time.time()
        z, m = gb.run_scvi(a, seed=seed)
        np.save(ROOT / "results" / "tables" / f"p2_clockint_latent_s{seed}.npy", z[gi])
        kw = dict(indices=gi, library_size=1e6, n_samples=25, return_mean=True, batch_size=1024)
        E = m.get_normalized_expression(transform_batch=GUR_BATCH, **kw)
        scores[f"SCVI_s{seed}"] = model.predict(zscore(person_matrix(np.asarray(E), person, p.index, gidx)))
        if seed == 0:
            E = m.get_normalized_expression(transform_batch=REF_BATCH, **kw)
            scores["SCVI-REF_s0"] = model.predict(zscore(person_matrix(np.asarray(E), person, p.index, gidx)))
        log("scVI seed", seed, f"{time.time() - t:.0f}s")
        pd.DataFrame(scores, index=p.index).to_csv(OUT / "p2_clockint_person.csv")

    S = pd.DataFrame(scores, index=p.index)
    rows = []
    for arm in S.columns:
        for adj in (False, True):
            s = r1.adjust(S[arm], p) if adj else S[arm]
            rows.append(dict(arm=arm, adjusted=adj, **r1.tests(s, p, 1, arm)))
    A = pd.DataFrame(rows)
    A.to_csv(OUT / "p2_clockint_arms.csv", index=False)

    w = p[p.group.isin(["young", "old"])]
    g = w.group.values
    yi, oi = np.where(g == "young")[0], np.where(g == "old")[0]
    rng = np.random.default_rng(1)
    boots = [np.r_[rng.choice(yi, len(yi)), rng.choice(oi, len(oi))] for _ in range(N_BOOT)]
    drows = []
    for arm in [c for c in S.columns if c != "RAW"]:
        for adj in (False, True):
            sr = (r1.adjust(S["RAW"], p) if adj else S["RAW"])[w.index].values
            sa = (r1.adjust(S[arm], p) if adj else S[arm])[w.index].values
            d = r1.auc(sa, g) - r1.auc(sr, g)
            bd = [r1.auc(sa[b], g[b]) - r1.auc(sr[b], g[b]) for b in boots]
            drows.append(dict(arm=arm, adjusted=adj, diff_vs_raw=d, ci_low=np.quantile(bd, .025),
                              ci_high=np.quantile(bd, .975)))
    Dd = pd.DataFrame(drows)
    Dd.to_csv(OUT / "p2_clockint_diff.csv", index=False)
    log("\n" + A[["arm", "adjusted", "auc", "ci_low", "ci_high", "p", "spearman"]].round(3).to_string()
        + "\n\n" + Dd.round(3).to_string())


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("L", "all"):
        run_loo()
    if what in ("I", "all"):
        run_integration()
