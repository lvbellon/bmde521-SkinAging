"""Amendment 18 (pre-registered 2026-12-13, docs/amendment18_preregistration.md): protected-variable heads, scored with
sex as a positive control. Training: scripts/run_scvi_age.py --version v2 --protect sex | sex,age (seeds 0-2).

| Score (section 5) | Code reused |
|---|---|
| Sex AUC (primary): Gur people under 60, 35 women x 11 men, leave-pair-out, probe on the other 44 people | scripts/gur_sex_control.py (same pair function, same cache, same bootstrap: 4,000 resamples of women and men over the fixed pair matrix, seeds averaged; same bootstrap seed for every family = paired differences) |
| Age AUC (Q2 + harm check): frozen Gur women test, 17 young x 7 old | scripts/gur_person_ci.py (same pair matrices and cache; people and seeds resampled; the same people draws for every family) |
| iLISI, robust ARI; selection rule within 0.02 of lambda = 0 (scvi_age_la0_ad0, seeds 0-2) | scripts/table2_metrics.py recipe (Skin Explorer cells, no Gur) |
Seeds 0-2 for every family (scVI and scVI-Age v2 as in Amendment 8).
Output: results/tables/a18_sex_heads.csv, a18_sex_heads_diff.csv, a18_tradeoff_runs.csv, a18_decision.md
Usage: python scripts/a18_sex_heads.py
"""
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import gur_person_ci as gpc  # noqa: E402
import gur_sex_control as gsc  # noqa: E402
from src import config, gur, metrics  # noqa: E402

S3 = ["", "_s1", "_s2"]
FAM = {
    "Gur alone (PCA 50)": ["reference_gur_pca50"],
    "scVI": ["scvi_seed0", "scvi_seed1", "scvi_seed2"],
    "scVI-Age v2": [f"scvi_age2_la10_ad0{s}" for s in S3],
    "scVI-Sex": [f"scvi_sex2_la10_ad0{s}" for s in S3],
    "scVI-Sex, shuffled sex": [f"scvi_sex2_la10_ad0_shuffled{s}" for s in S3],
    "scVI-Multi": [f"scvi_multi2_la10_ad0{s}" for s in S3],
}
BASE = [f"scvi_age_la0_ad0{s}" for s in S3]   # lambda = 0 of the same pipeline (selection rule)
NEW = ["scVI-Sex", "scVI-Sex, shuffled sex", "scVI-Multi"]
PROBES = ("linear", "knn")
T = config.TABLE_DIR
N_BOOT = 4000


def sex_mats():
    """Amendment 8 pair matrices (cached); computes the new runs with the same code."""
    adata = ad.read_h5ad(config.GUR_DATA)
    obs = gur.to_person_level(adata.obs)
    g = obs.dataset.astype(str).values == gsc.GUR
    lab = obs[g].drop_duplicates("donor_key").set_index("donor_key")
    under60 = lab.index[lab.age_group.astype(str).isin(["young", "middle"])].values
    sex = lab.sex.astype(str)
    women = np.array(sorted(set(under60) & set(sex.index[sex == "female"])))
    men = np.array(sorted(set(under60) & set(sex.index[sex == "male"])))
    assert (len(women), len(men)) == (35, 11), (len(women), len(men))
    cache = pickle.loads(gsc.CACHE.read_bytes())
    for runs in FAM.values():
        for m in runs:
            if all((m, p) in cache for p in PROBES):
                continue
            z_all = pd.DataFrame(np.load(config.GUR_EMB / f"{m}.npy"),
                                 index=np.load(config.GUR_EMB / f"{m}.obs_names.npy")).reindex(obs.index).values
            zg, dg = z_all[g], obs.donor_key.values[g].astype(str)
            k = np.isin(dg, under60)
            z, d = zg[k], dg[k]
            y = np.isin(d, men).astype(int)
            for probe in PROBES:
                metrics.set_probe(probe)
                M = np.zeros((len(women), len(men)))
                for i, a in enumerate(women):
                    for j, b in enumerate(men):
                        M[i, j] = metrics._pair_auc(z, y, d, ~np.isin(d, [a, b]), a, b, config.SEED)[1]
                cache[(m, probe)] = M
                gsc.CACHE.write_bytes(pickle.dumps(cache))
                print("sex pairs", m, probe, round(M.mean(), 3), flush=True)
            metrics.set_probe("linear")
    return cache, women, men


def age_boot(probe):
    """Family AUC and bootstrap draws for the frozen women age test (people and seeds resampled, people draws shared)."""
    names = [m for ms in FAM.values() for m in ms if m != "reference_gur_pca50"]
    mats, ny, no = gpc.pair_matrices(names, [probe])
    rng = np.random.default_rng(config.SEED)
    iy, io = rng.integers(ny, size=(N_BOOT, ny)), rng.integers(no, size=(N_BOOT, no))
    out = {}
    for fam, ms in FAM.items():
        ms = ["reference_gur_pca50"] if fam == "Gur alone (PCA 50)" else ms
        B = np.stack([np.array([mats[(m, probe)][np.ix_(a, b)].mean() for a, b in zip(iy, io)]) for m in ms])
        pick = rng.integers(len(ms), size=(N_BOOT, len(ms)))
        out[fam] = (np.mean([mats[(m, probe)].mean() for m in ms]), B[pick, np.arange(N_BOOT)[:, None]].mean(1))
    return out


def tradeoff():
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score
    obs_all = ad.read_h5ad(config.GUR_DATA, backed="r").obs.copy()
    keep = (obs_all.dataset.astype(str) != gsc.GUR).values
    obs = obs_all[keep]
    runs = {m: f for f in ["scVI-Age v2"] + NEW for m in FAM[f]} | {m: "lambda 0" for m in BASE}

    def load(m):
        return pd.DataFrame(np.load(config.GUR_EMB / f"{m}.npy"),
                            index=np.load(config.GUR_EMB / f"{m}.obs_names.npy")).reindex(obs_all.index).values[keep]
    embs = {m: load(m) for m in runs} | {"unintegrated_pca_d10": load("unintegrated_pca_d10")}
    scib = metrics.scib_table(obs, embs, unintegrated="unintegrated_pca_d10")[["iLISI", "KMeans ARI"]]
    lab = ~obs.cell_type.astype(str).isin(metrics.DROP_LABELS).values
    labels = obs.cell_type.astype(str).values[lab]
    k = len(np.unique(labels))
    rows = []
    for m, fam in runs.items():
        ari = np.mean([adjusted_rand_score(labels, KMeans(n_clusters=k, n_init=1, random_state=s).fit_predict(embs[m][lab]))
                       for s in range(10)])
        rows.append(dict(method=m, family=fam, iLISI=scib.loc[m, "iLISI"], kmeans_ari_robust=ari))
        print(rows[-1], flush=True)
    per = pd.DataFrame(rows)
    per.to_csv(T / "a18_tradeoff_runs.csv", index=False)
    return per.groupby("family")[["iLISI", "kmeans_ari_robust"]].mean()


def main():
    cache, women, men = sex_mats()
    tr = tradeoff()
    base = tr.loc["lambda 0"]
    rows, diffs = [], []
    for probe in PROBES:
        sx = {f: gsc.boot([cache[(m, probe)] for m in ms], women, men) for f, ms in FAM.items()}   # seed 0: paired
        ag = age_boot(probe)
        for f in FAM:
            r = dict(family=f, probe=probe, sex_auc=sx[f][0], sex_lo=sx[f][1], sex_hi=sx[f][2],
                     age_auc=ag[f][0], age_lo=np.percentile(ag[f][1], 2.5), age_hi=np.percentile(ag[f][1], 97.5))
            if f in tr.index:
                r.update(iLISI=tr.loc[f, "iLISI"], kmeans_ari_robust=tr.loc[f, "kmeans_ari_robust"],
                         passes_selection_rule=bool(tr.loc[f, "iLISI"] >= base.iLISI - 0.02
                                                    and tr.loc[f, "kmeans_ari_robust"] >= base.kmeans_ari_robust - 0.02))
            rows.append(r)

        def add(num, a, b, score):
            if score == "sex":
                pa, pb, da, db = sx[a][0], sx[b][0], sx[a][3], sx[b][3]
            else:
                pa, pb, da, db = ag[a][0], ag[b][0], ag[a][1], ag[b][1]
            d = da - db
            diffs.append(dict(comparison=num, description=f"{a} - {b}, {score} AUC", probe=probe, score=score,
                              diff=pa - pb, ci_lo=np.percentile(d, 2.5), ci_hi=np.percentile(d, 97.5)))
        add(1, "scVI-Sex", "scVI", "sex")
        add(1, "scVI-Sex", "scVI-Sex, shuffled sex", "sex")
        add(2, "scVI-Sex", "Gur alone (PCA 50)", "sex")
        add(3, "scVI-Multi", "scVI-Sex", "sex")
        add(3, "scVI-Multi", "scVI-Age v2", "age")
        add(4, "scVI-Sex", "scVI", "age")
    tab, dif = pd.DataFrame(rows), pd.DataFrame(diffs)
    tab.to_csv(T / "a18_sex_heads.csv", index=False)
    dif.to_csv(T / "a18_sex_heads_diff.csv", index=False)
    # decision rule (section 6), linear probe
    L = dif[dif.probe == "linear"].set_index("description")
    tl = tab[tab.probe == "linear"].set_index("family")
    c1a, c1b = L.loc["scVI-Sex - scVI, sex AUC"], L.loc["scVI-Sex - scVI-Sex, shuffled sex, sex AUC"]
    sel = bool(tl.loc["scVI-Sex", "passes_selection_rule"])
    if c1a.ci_lo > 0 and c1b.ci_lo > 0 and sel:
        row = ("Comparison 1 met: \"A within-dataset head protects a strong variable that plain scVI loses; with age, "
               "the same mechanism adds no confirmed signal because the age signal is weak in 7 old women.\"")
    elif c1a.ci_lo > 0 and c1b.ci_lo > 0:
        row = "Comparison 1 met but fails the selection rule: reported as a trade-off, not as a better method."
    elif c1b.ci_lo <= 0 <= c1b.ci_hi:
        row = ("Comparison 1 not met, shuffled control equal: \"The head mechanism does not protect even a strong "
               "variable at this sample size.\"")
    else:
        row = "Comparison 1 not met; none of the outcome rows applies exactly (see comparisons)."
    m1, m2 = L.loc["scVI-Multi - scVI-Sex, sex AUC"], L.loc["scVI-Multi - scVI-Age v2, age AUC"]
    two = (m1.ci_hi >= 0) and (m2.ci_hi >= 0) and bool(tl.loc["scVI-Multi", "passes_selection_rule"])
    h = L.loc["scVI-Sex - scVI, age AUC"]
    md = ["# Amendment 18 decision (generated by scripts/a18_sex_heads.py)", "", f"**Outcome (Q1):** {row}", "",
          f"**Q2 (two variables at once):** {'yes' if two else 'no'} (neither scVI-Multi difference has a CI below 0, "
          f"and scVI-Multi passes the selection rule: {bool(tl.loc['scVI-Multi', 'passes_selection_rule'])}).", "",
          f"**Harm check (comparison 4):** scVI-Sex minus scVI, age AUC {h['diff']:+.3f} "
          f"[{h.ci_lo:+.3f}, {h.ci_hi:+.3f}]: {'harm (CI below 0)' if h.ci_hi < 0 else 'no harm (CI not below 0)'}.",
          "", "| Arm | Sex AUC [95 % CI] | Age AUC, women [95 % CI] | iLISI | Robust ARI | Selection rule |",
          "|---|---|---|---|---|---|"]
    for f, r in tl.iterrows():
        tr_s = (f"{r.iLISI:.3f} | {r.kmeans_ari_robust:.3f} | {'pass' if r.passes_selection_rule else 'fail'}"
                if pd.notna(r.get("iLISI", np.nan)) else "– | – | –")
        md.append(f"| {f} | {r.sex_auc:.3f} [{r.sex_lo:.3f}, {r.sex_hi:.3f}] | {r.age_auc:.3f} [{r.age_lo:.3f}, "
                  f"{r.age_hi:.3f}] | {tr_s} |")
    md += ["", f"lambda = 0 reference: iLISI {base.iLISI:.3f}, robust ARI {base.kmeans_ari_robust:.3f}.", "",
           "| # | Comparison (linear probe) | Diff [95 % CI] |", "|---|---|---|"]
    for d, r in L.iterrows():
        md.append(f"| {r.comparison} | {d} | {r['diff']:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] |")
    (T / "a18_decision.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
