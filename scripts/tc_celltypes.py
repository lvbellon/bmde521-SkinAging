"""Phase 2 Q3: transfer-clock power in CD4 T cells and monocytes; see docs/p2_tc_celltypes_preregistration.md.

Usage: python scripts/tc_celltypes.py {cd4|mono}
"""
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tc_confirm import H, OUT, a3_score, auc, log, peters_weights, probe_lpo  # noqa: E402
from transferclock import SourceClock, detected, log_cpm, pseudobulk, read_gtex  # noqa: E402

NY, N_DRAWS, N_PERM, KS = 17, 200, 20, (2, 3, 5, 7)
CODES = {"cd4": 0, "mono": 1, "AIDA": 0, "OneK1K": 1, "Lupus_controls": 2, "female": 0, "male": 1}
GROUPS = (("AIDA", ("female", "male")), ("OneK1K", ("female", "male")), ("Lupus_controls", ("female",)))


def cohort(ct, name, a):
    rows = np.where(a.obs.dataset.astype(str).values == name)[0]
    sub = a[rows].to_memory()
    genes = sub.var_names.astype(str).values
    pb, _ = pseudobulk(sub.X, sub.obs.person.astype(str).values, genes)
    people = pd.read_csv(H / "blood" / f"blood_people_{ct}.csv", index_col=0).loc[pb.index]
    return sub, genes, pb, people


def one_draw(ct, cname, sex, k, shuffled, d, idx, age, scores, Xall):
    rng = np.random.default_rng([2028, CODES[ct], CODES[cname], CODES[sex], k, int(shuffled), d])
    a = rng.permutation(age) if shuffled else age
    pick = np.r_[rng.choice(idx[a < 40], NY, replace=False), rng.choice(idx[a >= 60], k, replace=False)]
    old = np.r_[np.zeros(NY, bool), np.ones(k, bool)]
    perms = [rng.permutation(old) for _ in range(N_PERM)]
    rec = dict(celltype=ct, cohort=cname, sex=sex, k=k, shuffled=shuffled, draw=d)
    for m, s in scores.items():
        sv = s[pick]
        obs = auc(sv, old)
        null = np.array([auc(sv, p) for p in perms])
        rec[f"{m}_auc"], rec[f"{m}_p"] = obs, ((null >= obs - 1e-12).sum() + 1) / (N_PERM + 1)
    Xd = Xall[pick]
    obs = probe_lpo(Xd, old)
    null = np.array([probe_lpo(Xd, p) for p in perms])
    rec["A1_auc"], rec["A1_p"] = obs, ((null >= obs - 1e-12).sum() + 1) / (N_PERM + 1)
    return rec


def main():
    ct = sys.argv[1]
    assert ct in ("cd4", "mono")
    sel = json.loads((OUT / "tc_dev_selected.json").read_text())
    log("frozen config", sel)
    src, meta = read_gtex(H / "external" / "gtex" / "gene_reads_2017-06-05_v8_whole_blood.gct.gz",
                          H / "external" / "gtex" / "GTEx_Analysis_v8_Annotations_SubjectPhenotypesDS.txt")
    a = ad.read_h5ad(H / "blood" / f"blood_{ct}.h5ad", backed="r")
    w = peters_weights()
    rows = []
    for cname, sexes in GROUPS:
        sub, genes, pb, people = cohort(ct, cname, a)
        g = detected(sub.X, genes, sel["threshold"])
        clock = SourceClock(model=sel["model"]).fit(src, meta.age.values, g)
        scores = {"TC": clock.transfer(pb, standardise=sel["standardise"]), "A3": a3_score(pb, w)[0]}
        L = log_cpm(pb)
        Xall = L[L.var().sort_values(ascending=False).index[:2000]].values
        log(ct, cname, "people", len(pb), "clock genes", len(g))
        for sex in sexes:
            idx = np.where(people.sex.values == sex)[0]
            age = people.age.values[idx]
            for k in KS:
                if (age >= 60).sum() < k or (age < 40).sum() < NY:
                    log("skip", cname, sex, k, "too few people")
                    continue
                for shuffled in (False, True):
                    rows += Parallel(n_jobs=12)(delayed(one_draw)(ct, cname, sex, k, shuffled, d, idx, age, scores,
                                                                  Xall) for d in range(N_DRAWS))
                    log(ct, cname, sex, k, "shuffled" if shuffled else "real", "done")
                    pd.DataFrame(rows).to_csv(OUT / f"tc_celltypes_{ct}_draws.csv", index=False)
    D = pd.DataFrame(rows)
    summ = []
    for (c, s, k), g in D.groupby(["cohort", "sex", "k"]):
        real, shuf = g[~g.shuffled], g[g.shuffled]
        for m in ("TC", "A1", "A3"):
            row = dict(celltype=ct, cohort=c, sex=s, k=k, method=m, mean_auc=real[f"{m}_auc"].mean(),
                       power=(real[f"{m}_p"] < 0.05).mean(), fpr=(shuf[f"{m}_p"] < 0.05).mean())
            if m != "A1":
                diff = real[f"{m}_auc"] - real["A1_auc"]
                row.update(mean_diff_vs_A1=diff.mean(), wins_vs_A1=((diff > 0) + 0.5 * (diff == 0)).mean())
            summ.append(row)
    S = pd.DataFrame(summ)
    S.to_csv(OUT / f"tc_celltypes_{ct}_summary.csv", index=False)
    log("\n" + S.round(3).to_string())
    p = S[(S.cohort == "AIDA") & (S.sex == "female") & (S.k == 3)].set_index("method")
    pt, pa, n = p.loc["TC", "power"], p.loc["A1", "power"], N_DRAWS
    se = np.sqrt(pt * (1 - pt) / n + pa * (1 - pa) / n)
    lo, hi = pt - pa - 1.96 * se, pt - pa + 1.96 * se
    ok = lo > 0 and p.loc["TC", "fpr"] <= 0.07
    res = dict(celltype=ct, tc_power=pt, a1_power=pa, diff=pt - pa, ci=[lo, hi], tc_fpr=p.loc["TC", "fpr"],
               confirmed=bool(ok))
    (OUT / f"tc_celltypes_{ct}_primary.json").write_text(json.dumps(res, indent=1))
    log("PRIMARY", res)


if __name__ == "__main__":
    main()
