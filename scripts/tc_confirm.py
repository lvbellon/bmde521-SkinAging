"""Phase 2 TC confirmation on AIDA and lupus controls (docs/p2_transfer_clock_design.md; run only after
docs/p2_transfer_clock_frozen.md is committed).

Methods per person score (never fitted on the target's ages, except A1 which is the point of comparison):
  TC  transfer clock, frozen configuration (tc_dev_selected.json)
  A2  same clock, no target standardisation
  A3  Peters 2015 published 1,497-gene signature (discovery Z x target-standardised log CPM)
  R   clock trained on OneK1K pseudobulk (same cell type, exact ages), transferred with the frozen standardisation
  A1  probe trained on the small cohort: leave-pair-out logistic regression (C = 0.1) on standardised PCs
      (min(50, n_train - 1)) of the 2,000 most variable genes, fitted on the training people only
Regimes: small (200 draws of 17 young < 40 + 7 old >= 60 per sex; 200 label permutations per draw; FPR from draws
with ages shuffled within sex) and full (all people; A1 by 10-fold person cross-validation instead of leave-pair-out).
Output: results/tables/tc_confirm_draws.csv, tc_confirm_small.csv, tc_confirm_full.csv
"""
import json
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from transferclock import SourceClock, detected, log_cpm, person_test, pseudobulk, read_gtex

H = Path.home() / "bmde521_data"
OUT = Path(__file__).resolve().parents[1] / "results" / "tables"
N_DRAWS, N_PERM, NY, NO = 200, 200, 17, 7


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def auc(s, old):
    return mannwhitneyu(s[old], s[~old]).statistic / (old.sum() * (~old).sum())


def cohort(name, a):
    rows = np.where(a.obs.dataset.astype(str).values == name)[0]
    sub = a[rows].to_memory()
    genes = sub.var.feature_name.astype(str).values
    pb, cov = pseudobulk(sub.X, sub.obs.person.astype(str).values, genes)
    people = pd.read_csv(H / "blood" / "blood_people.csv", index_col=0).loc[pb.index]
    return sub, genes, pb, people


def peters_weights():
    x = pd.read_excel(H / "external" / "peters2015" / "sd_436.xlsx", sheet_name=0, header=None)
    hdr = x.iloc[2].astype(str).tolist()
    d = x.iloc[3:].copy()
    d.columns = [f"{h}_{i}" for i, h in enumerate(hdr)]
    gene = d[[c for c in d.columns if c.startswith("NEW-Gene-ID")][0]].astype(str)
    z = pd.to_numeric(d[[c for c in d.columns if c.startswith("Zscore")][0]], errors="coerce")
    sig = (d[[c for c in d.columns if c.startswith("sign-DISC")][0]] == "y") & \
          (d[[c for c in d.columns if c.startswith("sign-REPL")][0]] == "y")
    w = pd.Series(z[sig].values, index=gene[sig].values).groupby(level=0).mean().dropna()
    log("Peters signature genes", len(w))
    return w


def a3_score(pb, w):
    L = log_cpm(pb)
    g = [x for x in w.index if x in L.columns]
    Z = (L[g] - L[g].mean()) / L[g].std().replace(0, 1)
    return Z.values @ w[g].values, len(g)


def probe_lpo(X, old, rng_seed=0):
    """Leave-pair-out over all young x old pairs of the draw; returns AUC = share of pairs ranked correctly."""
    yi, oi = np.where(~old)[0], np.where(old)[0]
    hits = []
    for a in yi:
        for b in oi:
            tr = np.setdiff1d(np.arange(len(old)), [a, b])
            Xt = X[tr]
            mu, sd = Xt.mean(0), Xt.std(0) + 1e-8
            p = PCA(min(50, len(tr) - 1), random_state=rng_seed).fit((Xt - mu) / sd)
            Zt = p.transform((Xt - mu) / sd)
            m = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000).fit(Zt, old[tr])
            s = m.decision_function(p.transform((X[[a, b]] - mu) / sd))
            hits.append(1.0 if s[1] > s[0] else 0.5 if s[1] == s[0] else 0.0)
    return float(np.mean(hits))


def small_regime(cname, sexes, scores, pb, people, rng):
    L = log_cpm(pb)
    top = L.var().sort_values(ascending=False).index[:2000]
    Xall = L[top].values
    rows = []
    for sex in sexes:
        idx = np.where(people.sex.values == sex)[0]
        age = people.age.values[idx]
        for shuffled in (False, True):
            for d in range(N_DRAWS):
                a = age.copy()
                if shuffled:
                    a = rng.permutation(a)
                y = idx[a < 40]; o = idx[a >= 60]
                if len(y) < NY or len(o) < NO:
                    continue
                pick = np.r_[rng.choice(y, NY, replace=False), rng.choice(o, NO, replace=False)]
                old = np.r_[np.zeros(NY, bool), np.ones(NO, bool)]
                perms = [rng.permutation(old) for _ in range(N_PERM)]
                rec = dict(cohort=cname, sex=sex, shuffled=shuffled, draw=d)
                for m, s in scores.items():
                    sv = s[pick]
                    obs = auc(sv, old)
                    null = np.array([auc(sv, p) for p in perms])
                    rec[f"{m}_auc"], rec[f"{m}_p200"] = obs, ((null >= obs - 1e-12).sum() + 1) / (N_PERM + 1)
                    rec[f"{m}_p"] = ((null[:20] >= obs - 1e-12).sum() + 1) / 21     # same 20 permutations as A1
                Xd = Xall[pick]
                obs = probe_lpo(Xd, old)
                null = np.array([probe_lpo(Xd, p) for p in perms[:20]])        # A1 null: 20 permutations (cost)
                rec["A1_auc"], rec["A1_p"] = obs, ((null >= obs - 1e-12).sum() + 1) / (len(null) + 1)
                rows.append(rec)
            log(cname, sex, "shuffled" if shuffled else "real", "draws done")
    return pd.DataFrame(rows)


def full_regime(cname, scores, pb, people):
    rows = []
    for m, s in scores.items():
        r = person_test(s, people.age.values, people.sex.values, n_perm=2000, n_boot=2000)
        rows.append(r.assign(method=m, cohort=cname))
    L = log_cpm(pb)
    top = L.var().sort_values(ascending=False).index[:2000]
    X = L[top].values
    keep = (people.age.values < 40) | (people.age.values >= 60)
    for sex in np.unique(people.sex.values):
        mk = keep & (people.sex.values == sex)
        if mk.sum() < 20:
            continue
        Xs, old = X[mk], people.age.values[mk] >= 60
        oof = np.zeros(mk.sum())
        for tr, te in StratifiedKFold(10, shuffle=True, random_state=0).split(Xs, old):
            mu, sd = Xs[tr].mean(0), Xs[tr].std(0) + 1e-8
            p = PCA(min(50, len(tr) - 1), random_state=0).fit((Xs[tr] - mu) / sd)
            mdl = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000).fit(p.transform((Xs[tr] - mu) / sd), old[tr])
            oof[te] = mdl.decision_function(p.transform((Xs[te] - mu) / sd))
        rows.append(pd.DataFrame([dict(sex=sex, n_young=int((~old).sum()), n_old=int(old.sum()), auc=auc(oof, old),
                                       method="A1 (10-fold)", cohort=cname)]))
    return pd.concat(rows, ignore_index=True)


def main():
    sel = json.loads((OUT / "tc_dev_selected.json").read_text())
    log("frozen configuration", sel)
    src, meta = read_gtex(H / "external" / "gtex" / "gene_reads_2017-06-05_v8_whole_blood.gct.gz",
                          H / "external" / "gtex" / "GTEx_Analysis_v8_Annotations_SubjectPhenotypesDS.txt")
    a = ad.read_h5ad(H / "blood" / "blood_cd8.h5ad", backed="r")
    _, _, pb_ref, people_ref = cohort("OneK1K", a)
    w = peters_weights()
    rng = np.random.default_rng(2026)
    draws, fulls = [], []
    for cname, sexes in (("AIDA", ("female", "male")), ("Lupus_controls", ("female",))):
        sub, genes, pb, people = cohort(cname, a)
        g = detected(sub.X, genes, sel["threshold"])
        clock = SourceClock(model=sel["model"]).fit(src, meta.age.values, g)
        ref = SourceClock(model=sel["model"]).fit(pb_ref, people_ref.age.values, g)
        scores = {"TC": clock.transfer(pb, standardise=sel["standardise"]),
                  "A2": clock.transfer(pb, standardise="none"),
                  "A3": a3_score(pb, w)[0],
                  "R": ref.transfer(pb, standardise=sel["standardise"])}
        log(cname, "people", len(pb), "clock genes", len(clock.genes))
        fulls.append(full_regime(cname, scores, pb, people))
        draws.append(small_regime(cname, sexes, scores, pb, people, rng))
        pd.concat(draws).to_csv(OUT / "tc_confirm_draws.csv", index=False)
        pd.concat(fulls).to_csv(OUT / "tc_confirm_full.csv", index=False)
    D = pd.concat(draws)
    summ = []
    for (c, s), g in D.groupby(["cohort", "sex"]):
        real, shuf = g[~g.shuffled], g[g.shuffled]
        for m in ("TC", "A1", "A2", "A3", "R"):
            row = dict(cohort=c, sex=s, method=m, draws=len(real), mean_auc=real[f"{m}_auc"].mean(),
                       power=(real[f"{m}_p"] < 0.05).mean(), fpr=(shuf[f"{m}_p"] < 0.05).mean())
            if m != "A1":
                row.update(power_200perm=(real[f"{m}_p200"] < 0.05).mean(), fpr_200perm=(shuf[f"{m}_p200"] < 0.05).mean())
            if m != "A1":
                diff = real[f"{m}_auc"] - real["A1_auc"]
                row.update(mean_diff_vs_A1=diff.mean(), share_wins_vs_A1=(diff > 0).mean())
            summ.append(row)
    S = pd.DataFrame(summ)
    S.to_csv(OUT / "tc_confirm_small.csv", index=False)
    log("\n" + S.round(3).to_string() + "\n\n" + pd.concat(fulls).round(3).to_string())


if __name__ == "__main__":
    main()
