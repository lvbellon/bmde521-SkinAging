"""Phase 2 C: transfer-clock power on the fresh Sound Life cohort; see docs/p2_tc_fresh_cohort_preregistration.md.

Same method and draws as scripts/tc_celltypes.py, with three pre-registered changes:
- cohort code 3 (Sound Life) in the draw seeds;
- men are secondary, with 12 young people (only 12 young men exist);
- each draw records its set of old people, for the dependence check (rule 3).
Usage: python scripts/p2_tc_fresh.py {cd4|cd8}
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

N_DRAWS, N_PERM, KS = 200, 20, (2, 3, 5)
NY = {"female": 17, "male": 12}
CODES = {"cd4": 0, "cd8": 2, "female": 0, "male": 1}
COHORT = 3


def one_draw(ct, sex, k, shuffled, d, idx, age, scores, Xall):
    rng = np.random.default_rng([2028, CODES[ct], COHORT, CODES[sex], k, int(shuffled), d])
    a = rng.permutation(age) if shuffled else age
    old_pick = rng.choice(idx[a >= 60], k, replace=False)
    pick = np.r_[rng.choice(idx[a < 40], NY[sex], replace=False), old_pick]
    old = np.r_[np.zeros(NY[sex], bool), np.ones(k, bool)]
    perms = [rng.permutation(old) for _ in range(N_PERM)]
    rec = dict(celltype=ct, cohort="SoundLife", sex=sex, k=k, shuffled=shuffled, draw=d,
               old_set="|".join(map(str, sorted(old_pick))))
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
    assert ct in ("cd4", "cd8")
    sel = json.loads((OUT / "tc_dev_selected.json").read_text())
    log("frozen config", sel)
    src, meta = read_gtex(H / "external" / "gtex" / "gene_reads_2017-06-05_v8_whole_blood.gct.gz",
                          H / "external" / "gtex" / "GTEx_Analysis_v8_Annotations_SubjectPhenotypesDS.txt")
    sub = ad.read_h5ad(H / "blood" / f"soundlife_{ct}.h5ad")
    genes = sub.var_names.astype(str).values
    pb, _ = pseudobulk(sub.X, sub.obs.person.astype(str).values, genes)
    people = pd.read_csv(H / "blood" / "soundlife_people.csv", index_col=0).loc[pb.index]
    # design check (pre-registered): depth of young vs old people
    umi = pd.Series(np.asarray(sub.X.sum(1)).ravel(), index=sub.obs.person.astype(str).values).groupby(level=0).median()
    depth = people.assign(median_umi=umi.reindex(people.index).values).groupby(["sex", "age_group"]).median_umi.median()
    log("median UMI per cell, person medians by group:\n" + depth.round(0).to_string())
    depth.rename("median_umi").to_csv(OUT / f"p2_tc_fresh_{ct}_depth.csv")
    g = detected(sub.X, genes, sel["threshold"])
    clock = SourceClock(model=sel["model"]).fit(src, meta.age.values, g)
    scores = {"TC": clock.transfer(pb, standardise=sel["standardise"]), "A3": a3_score(pb, peters_weights())[0]}
    L = log_cpm(pb)
    Xall = L[L.var().sort_values(ascending=False).index[:2000]].values
    log(ct, "people", len(pb), "clock genes", len(g))
    rows = []
    for sex in ("female", "male"):
        idx = np.where(people.sex.values == sex)[0]
        age = people.age.values[idx]
        for k in KS:
            if (age >= 60).sum() < k or (age < 40).sum() < NY[sex]:
                log("skip", sex, k, "too few people")
                continue
            for shuffled in (False, True):
                rows += Parallel(n_jobs=12)(delayed(one_draw)(ct, sex, k, shuffled, d, idx, age, scores, Xall)
                                            for d in range(N_DRAWS))
                log(ct, sex, k, "shuffled" if shuffled else "real", "done")
    D = pd.DataFrame(rows)
    D.to_csv(OUT / f"p2_tc_fresh_{ct}_draws.csv", index=False)
    summ = []
    for (s, k), g in D.groupby(["sex", "k"]):
        real, shuf = g[~g.shuffled], g[g.shuffled]
        for m in ("TC", "A1", "A3"):
            row = dict(celltype=ct, sex=s, k=k, n_young=NY[s], method=m, mean_auc=real[f"{m}_auc"].mean(),
                       power=(real[f"{m}_p"] < 0.05).mean(), fpr=(shuf[f"{m}_p"] < 0.05).mean())
            if m != "A1":
                diff = real[f"{m}_auc"] - real["A1_auc"]
                row.update(mean_diff_vs_A1=diff.mean(), wins_vs_A1=((diff > 0) + 0.5 * (diff == 0)).mean())
            summ.append(row)
    S = pd.DataFrame(summ)
    S.to_csv(OUT / f"p2_tc_fresh_{ct}_summary.csv", index=False)
    log("\n" + S.round(3).to_string())
    if ct != "cd4":
        return
    p = S[(S.sex == "female") & (S.k == 3)].set_index("method")
    pt, pa, n = p.loc["TC", "power"], p.loc["A1", "power"], N_DRAWS
    se = np.sqrt(pt * (1 - pt) / n + pa * (1 - pa) / n)
    lo, hi = pt - pa - 1.96 * se, pt - pa + 1.96 * se
    r = D[(D.sex == "female") & (D.k == 3) & ~D.shuffled]
    per_set = r.groupby("old_set").agg(n=("draw", "size"), tc=("TC_p", lambda x: (x < 0.05).mean()),
                                       a1=("A1_p", lambda x: (x < 0.05).mean()))
    per_set.to_csv(OUT / "p2_tc_fresh_cd4_oldsets.csv")
    n_ok, n_sets = int((per_set.tc >= per_set.a1).sum()), len(per_set)
    rule1, rule2, rule3 = bool(lo > 0), bool(p.loc["TC", "fpr"] <= 0.07), bool(n_ok >= 8)
    verdict = ("CONFIRMED IN A FRESH COHORT" if rule1 and rule2 and rule3 else
               "CONSISTENT BUT NOT CONFIRMED" if rule1 and rule2 else "NOT CONFIRMED")
    res = dict(celltype=ct, tc_power=pt, a1_power=pa, diff=pt - pa, ci=[lo, hi], tc_fpr=p.loc["TC", "fpr"],
               old_sets=n_sets, sets_tc_ge_a1=n_ok, rule1=rule1, rule2=rule2, rule3=rule3, verdict=verdict)
    (OUT / "p2_tc_fresh_cd4_primary.json").write_text(json.dumps(res, indent=1))
    log("PRIMARY", res)


if __name__ == "__main__":
    main()
