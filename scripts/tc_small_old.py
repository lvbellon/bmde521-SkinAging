"""Phase 2 TC follow-up: 17 young + k old (k = 2, 3, 5); see docs/p2_tc_small_old_preregistration.md."""
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tc_confirm import H, OUT, a3_score, auc, cohort, log, peters_weights, probe_lpo  # noqa: E402
from transferclock import SourceClock, detected, log_cpm, read_gtex  # noqa: E402

NY, N_DRAWS, N_PERM, KS = 17, 200, 20, (2, 3, 5)
CODES = {"AIDA": 0, "Lupus_controls": 1, "female": 0, "male": 1}


def one_draw(cname, sex, k, shuffled, d, idx, age, scores, Xall):
    rng = np.random.default_rng([2027, CODES[cname], CODES[sex], k, int(shuffled), d])
    a = rng.permutation(age) if shuffled else age
    pick = np.r_[rng.choice(idx[a < 40], NY, replace=False), rng.choice(idx[a >= 60], k, replace=False)]
    old = np.r_[np.zeros(NY, bool), np.ones(k, bool)]
    perms = [rng.permutation(old) for _ in range(N_PERM)]
    rec = dict(cohort=cname, sex=sex, k=k, shuffled=shuffled, draw=d)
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
    sel = json.loads((OUT / "tc_dev_selected.json").read_text())
    src, meta = read_gtex(H / "external" / "gtex" / "gene_reads_2017-06-05_v8_whole_blood.gct.gz",
                          H / "external" / "gtex" / "GTEx_Analysis_v8_Annotations_SubjectPhenotypesDS.txt")
    a = ad.read_h5ad(H / "blood" / "blood_cd8.h5ad", backed="r")
    _, _, pb_ref, people_ref = cohort("OneK1K", a)
    w = peters_weights()
    rows = []
    for cname, sexes in (("AIDA", ("female", "male")), ("Lupus_controls", ("female",))):
        sub, genes, pb, people = cohort(cname, a)
        g = detected(sub.X, genes, sel["threshold"])
        clock = SourceClock(model=sel["model"]).fit(src, meta.age.values, g)
        ref = SourceClock(model=sel["model"]).fit(pb_ref, people_ref.age.values, g)
        scores = {"TC": clock.transfer(pb, standardise=sel["standardise"]),
                  "A2": clock.transfer(pb, standardise="none"),
                  "A3": a3_score(pb, w)[0],
                  "R": ref.transfer(pb, standardise=sel["standardise"])}
        L = log_cpm(pb)
        Xall = L[L.var().sort_values(ascending=False).index[:2000]].values
        for sex in sexes:
            idx = np.where(people.sex.values == sex)[0]
            age = people.age.values[idx]
            for k in KS:
                for shuffled in (False, True):
                    rows += Parallel(n_jobs=12)(delayed(one_draw)(cname, sex, k, shuffled, d, idx, age, scores, Xall)
                                                for d in range(N_DRAWS))
                    log(cname, sex, k, "shuffled" if shuffled else "real", "done")
                    pd.DataFrame(rows).to_csv(OUT / "tc_small_old_draws.csv", index=False)
    D = pd.DataFrame(rows)
    summ = []
    for (c, s, k), g in D.groupby(["cohort", "sex", "k"]):
        real, shuf = g[~g.shuffled], g[g.shuffled]
        for m in ("TC", "A1", "A2", "A3", "R"):
            row = dict(cohort=c, sex=s, k=k, method=m, mean_auc=real[f"{m}_auc"].mean(),
                       power=(real[f"{m}_p"] < 0.05).mean(), fpr=(shuf[f"{m}_p"] < 0.05).mean())
            if m != "A1":
                diff = real[f"{m}_auc"] - real["A1_auc"]
                row.update(mean_diff_vs_A1=diff.mean(), wins_vs_A1=((diff > 0) + 0.5 * (diff == 0)).mean())
            summ.append(row)
    S = pd.DataFrame(summ)
    S.to_csv(OUT / "tc_small_old_summary.csv", index=False)
    log("\n" + S.round(3).to_string())


if __name__ == "__main__":
    main()
