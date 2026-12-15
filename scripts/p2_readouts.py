"""Phase 2 A: ageing readouts without a Gur-trained probe (docs/p2_readouts_preregistration.md). 2026-12-15.

R1 external GTEx skin clock on Gur fibroblast pseudobulk; R2 fibroblast identity margin; R3 transcriptional noise.
Output: results/tables/p2_readouts_person.csv (scores per person), p2_readouts.csv (tests), p2_readouts_clock.csv
(GTEx CV). Usage: python scripts/p2_readouts.py (skin-main env)
"""
import gzip
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from scipy.stats import mannwhitneyu, rankdata, spearmanr
from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import KFold, cross_val_predict

H = Path.home() / "bmde521_data"
G = H / "external" / "gtex"
OUT = Path(__file__).resolve().parents[1] / "results" / "tables"
TISS = {"sun_exposed": "gene_reads_2017-06-05_v8_skin_sun_exposed_lower_leg.gct.gz",
        "not_sun_exposed": "gene_reads_2017-06-05_v8_skin_not_sun_exposed_suprapubic.gct.gz"}
N_PERM, N_BOOT, DEPTH = 10000, 4000, 500


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ data
def gur():
    m = ad.read_h5ad(H / "processed" / "mrvi_gur_counts.h5ad")
    z = np.load(H / "semiprofiler" / "gur_counts.npz")
    X = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    genes = pd.read_csv(H / "semiprofiler" / "gur_genes.csv").iloc[:, 0].astype(str).values
    o = pd.read_csv(H / "semiprofiler" / "gur_obs.csv", index_col=0)
    assert (o.index.str.replace("^gur_", "", regex=True) == m.obs_names).all() and X.shape == (len(o), len(genes))
    a = ad.AnnData(X.astype(np.float32), obs=m.obs[["sample", "person", "age", "sex", "subtype"]].copy())
    a.var_names = genes
    return a[:, ~a.var_names.duplicated()].copy()


def people_table(a):
    tot = np.asarray(a.X.sum(1)).ravel()
    d = a.obs.assign(umi=tot)
    p = d.groupby("person").agg(age=("age", "first"), sex=("sex", "first"), n_cells=("umi", "size"),
                                samples=("sample", "nunique"), med_umi=("umi", "median"))
    w = p.sex == "female"
    p["group"] = np.where(w & (p.age < 40), "young", np.where(w & (p.age >= 60), "old", ""))
    assert (p.group == "young").sum() == 17 and (p.group == "old").sum() == 7, p.group.value_counts()
    return p


# ------------------------------------------------------------------ R1 clock
def gtex(tissue):
    with gzip.open(G / TISS[tissue], "rt") as f:
        f.readline(); f.readline()
        df = pd.read_csv(f, sep="\t")
    df = df.drop(columns=[c for c in ("id", "Name") if c in df.columns]).groupby("Description").sum()
    subj = pd.read_csv(G / "GTEx_Analysis_v8_Annotations_SubjectPhenotypesDS.txt", sep="\t", index_col=0)
    age = subj.loc[["-".join(c.split("-")[:2]) for c in df.columns], "AGE"].str[:2].astype(int).values + 4.5
    return df / df.sum(0) * 1e6, age


def clock(a, p, tissue):
    cpm_g, age = gtex(tissue)
    det = np.asarray((a.X > 0).mean(0)).ravel()
    gur_genes = set(a.var_names[det >= 0.10])
    genes = [g for g in cpm_g.index[cpm_g.mean(1) >= 1] if g in gur_genes]
    Xg = np.log1p(cpm_g.loc[genes].T.values)
    Xg = (Xg - Xg.mean(0)) / (Xg.std(0) + 1e-8)
    model = ElasticNetCV(l1_ratio=0.5, cv=5, n_alphas=50, max_iter=5000, n_jobs=-1, random_state=0)
    cv = cross_val_predict(ElasticNetCV(l1_ratio=0.5, cv=5, n_alphas=50, max_iter=5000, n_jobs=-1, random_state=0),
                           Xg, age, cv=KFold(5, shuffle=True, random_state=0))
    model.fit(Xg, age)
    rho = spearmanr(cv, age)[0]
    # Gur pseudobulk per person (all fibroblasts, all samples)
    ag = a[:, genes]
    M = pd.DataFrame(index=p.index, columns=genes, dtype=float)
    for per, idx in ag.obs.groupby("person").indices.items():
        M.loc[per] = np.asarray(ag.X[idx].sum(0)).ravel()
    tot = np.asarray(a.X.sum(1)).ravel()
    lib = pd.Series(tot, index=a.obs_names).groupby(a.obs.person.values).sum().reindex(p.index)
    Xq = np.log1p(M.values / lib.values[:, None] * 1e6)
    Xq = (Xq - Xq.mean(0)) / (Xq.std(0) + 1e-8)
    log(tissue, "clock genes", len(genes), "nonzero", int((model.coef_ != 0).sum()), "GTEx CV Spearman", round(rho, 3),
        "n", len(age))
    return model.predict(Xq), dict(tissue=tissue, n_gtex=len(age), genes=len(genes),
                                   nonzero=int((model.coef_ != 0).sum()), cv_spearman=rho, alpha=model.alpha_)


# ------------------------------------------------------------------ R2, R3
def embed(a):
    rng = np.random.default_rng(0)
    X = a.X.tocsr().astype(np.int64)
    tot = np.asarray(X.sum(1)).ravel()
    keep = np.where(tot >= DEPTH)[0]
    rows = []
    for i in keep:                                   # downsample each cell to DEPTH UMIs without replacement
        s, e = X.indptr[i], X.indptr[i + 1]
        cnt = rng.multivariate_hypergeometric(X.data[s:e], DEPTH)
        rows.append(sp.csr_matrix((cnt, X.indices[s:e], [0, e - s]), shape=(1, X.shape[1])))
    b = ad.AnnData(sp.vstack(rows).astype(np.float32), obs=a.obs.iloc[keep].copy(), var=a.var.copy())
    sc.pp.normalize_total(b, target_sum=1e4)
    sc.pp.log1p(b)
    sc.pp.highly_variable_genes(b, n_top_genes=2000)
    b = b[:, b.var.highly_variable].copy()
    sc.pp.pca(b, n_comps=30, random_state=0)
    log("R2/R3 cells kept", b.n_obs, "of", a.n_obs)
    return b.obsm["X_pca"], b.obs


def identity_noise(Z, obs, people):
    st, per = obs.subtype.astype(str).values, obs.person.astype(str).values
    subs = np.unique(st)
    S = {s: Z[st == s].sum(0) for s in subs}
    N = {s: (st == s).sum() for s in subs}
    r2, r3 = {}, {}
    for pp in people:
        mine = per == pp
        cent = {}
        for s in subs:                                  # leave-person-out centroids
            k = mine & (st == s)
            n = N[s] - k.sum()
            cent[s] = (S[s] - Z[k].sum(0)) / n if n > 0 else np.full(Z.shape[1], np.nan)
        C = np.vstack([cent[s] for s in subs])
        m2, m3 = [], []
        for j, s in enumerate(subs):
            idx = np.where(mine & (st == s))[0]
            if len(idx) >= 5:
                d = np.linalg.norm(Z[idx][:, None, :] - C[None], axis=2)
                own = d[:, j]
                other = np.nanmin(np.delete(d, j, axis=1), axis=1)
                m2.append(np.mean((other - own) / np.maximum(other, own)))
            if len(idx) >= 10:
                D = np.linalg.norm(Z[idx][:, None, :] - Z[idx][None], axis=2)
                m3.append(D[np.triu_indices(len(idx), 1)].mean())
        r2[pp] = np.mean(m2) if m2 else np.nan
        r3[pp] = np.mean(m3) if m3 else np.nan
    return pd.Series(r2), pd.Series(r3)


# ------------------------------------------------------------------ tests
def auc(score, grp):
    o, y = score[grp == "old"], score[grp == "young"]
    return mannwhitneyu(o, y).statistic / (len(o) * len(y))


def tests(score, p, sign, name):
    rng = np.random.default_rng(0)
    s = sign * score.reindex(p.index).astype(float)
    ok = s.notna()
    w = p[ok & p.group.isin(["young", "old"])]
    sw, g = s[w.index].values, w.group.values
    obs_auc = auc(sw, g)
    null = np.array([auc(sw, rng.permutation(g)) for _ in range(N_PERM)])
    yi, oi = np.where(g == "young")[0], np.where(g == "old")[0]
    boot = []
    for _ in range(N_BOOT):
        b = np.concatenate([rng.choice(yi, len(yi)), rng.choice(oi, len(oi))])
        boot.append(auc(sw[b], g[b]))
    a2 = p[ok]
    sa, age, sex = s[a2.index].values, a2.age.values, a2.sex.values
    rho = spearmanr(sa, age)[0]
    nr = []
    for _ in range(2000 if N_PERM > 2000 else N_PERM):
        pa = age.copy()
        for x in np.unique(sex):
            i = np.where(sex == x)[0]
            pa[i] = rng.permutation(pa[i])
        nr.append(spearmanr(sa, pa)[0])
    nr = np.array(nr)
    return dict(readout=name, n_people=int(ok.sum()), n_women_tested=len(w), auc=obs_auc,
                ci_low=np.quantile(boot, .025), ci_high=np.quantile(boot, .975),
                p=((null >= obs_auc - 1e-12).sum() + 1) / (N_PERM + 1), spearman=rho,
                spearman_p=((nr >= rho - 1e-12).sum() + 1) / (len(nr) + 1))


def adjust(score, p):
    s = score.reindex(p.index).astype(float)
    ok = s.notna()
    C = np.column_stack([np.ones(ok.sum()), np.log(p.med_umi[ok]), np.log(p.n_cells[ok]), p.samples[ok]])
    beta, *_ = np.linalg.lstsq(C, s[ok].values, rcond=None)
    return pd.Series(s[ok].values - C @ beta, index=s.index[ok])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    a = gur()
    p = people_table(a)
    log("people", len(p), p.group.value_counts().to_dict())
    scores, info = {}, []
    for t in TISS:
        sc_, inf = clock(a, p, t)
        scores[f"R1 clock ({t})"] = pd.Series(sc_, index=p.index)
        info.append(inf)
    pd.DataFrame(info).to_csv(OUT / "p2_readouts_clock.csv", index=False)
    Z, obs = embed(a)
    r2, r3 = identity_noise(Z, obs, p.index)
    scores["R2 identity"], scores["R3 noise"] = r2, r3
    sign = {"R1 clock (sun_exposed)": 1, "R1 clock (not_sun_exposed)": 1, "R2 identity": -1, "R3 noise": 1}
    pd.concat([p, pd.DataFrame(scores)], axis=1).to_csv(OUT / "p2_readouts_person.csv")
    rows = []
    for k, v in scores.items():
        rows.append({**tests(v, p, sign[k], k), "adjusted": False})
        rows.append({**tests(adjust(v, p), p, sign[k], k), "adjusted": True})
        log(k, "done")
    t = pd.DataFrame(rows)
    main_ = t[~t.adjusted & t.readout.isin(["R1 clock (sun_exposed)", "R2 identity", "R3 noise"])]
    order = main_.p.sort_values().index
    holm, run = {}, 0.0
    for i, ix in enumerate(order):                      # Holm step-down over R1-R3
        run = max(run, min(1.0, (len(order) - i) * main_.p[ix]))
        holm[ix] = run
    t["p_holm"] = pd.Series(holm)
    t.to_csv(OUT / "p2_readouts.csv", index=False)
    log("\n" + pd.DataFrame(info).round(3).to_string() + "\n\n" + t.round(3).to_string())


if __name__ == "__main__":
    main()
