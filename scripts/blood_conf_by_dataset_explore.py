"""EXPLORATORY (not pre-registered, asked by the author on 2026-12-13 after Amendment 15 was scored):
Amendment 15 within-dataset AUC split by dataset (OneK1K, AIDA) instead of averaged, per sex, at balanced and strong.
Question: does the loss of age in men at "strong" come from AIDA, where only 4 old men remain?

Uses the cached out-of-fold person scores of the primary analysis (<data>/blood/conf/scores); nothing is retrained.
Bootstrap as in Amendment 15 (draws, people within dataset x age group, seed members resampled), 4,000 resamples,
same resamples for balanced and strong differences within a family. Linear probe (primary).
Output: results/tables/blood_conf_explore_by_dataset.{csv,md}. Supplement only.

  python scripts/blood_conf_by_dataset_explore.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import blood_confounding as bc  # noqa: E402

from src import config  # noqa: E402

FAMS = {f: ms for f, (ms, k) in bc.FAMILIES.items() if f not in ("CellANOVA",)}
LEVELS = ("balanced", "partial", "strong")
PROBE = "linear"
OUT = config.TABLE_DIR / "blood_conf_explore_by_dataset"


SEXES_X = ("female", "male", "both")   # both = women and men pooled (added 2026-12-13, same session)


def _strata(p, sex):
    if sex != "both":
        return bc.strata_index(p, sex)
    f, m = bc.strata_index(p, "female"), bc.strata_index(p, "male")
    return {ds: (np.concatenate([f[ds][0], m[ds][0]]), np.concatenate([f[ds][1], m[ds][1]])) for ds in f}


def load_scores():
    S = {}
    for level in LEVELS:
        for dr in bc.DRAWS:
            t = bc.tag(level, dr)
            for ms in FAMS.values():
                for m in ms:
                    S[(t, m)] = pd.read_csv(bc.SCORES / f"{t}__{m}__{PROBE}.csv", index_col=0).iloc[:, 0]
    return S


def main():
    S = load_scores()
    rng = np.random.default_rng(1213)
    rows, boot = [], {}
    for level in LEVELS:
        lt = [bc.tag(level, dr) for dr in bc.DRAWS]
        P = {t: bc.people(t) for t in lt}
        for sex in SEXES_X:
            st = {t: _strata(P[t], sex) for t in lt}
            for ds in (bc.DS1, bc.DS2):
                n_old, n_young = len(st[lt[0]][ds][0]), len(st[lt[0]][ds][1])
                B = {f: np.empty(bc.N_BOOT) for f in FAMS}
                for i in range(bc.N_BOOT):
                    picks = rng.choice(len(lt), len(lt))
                    ix = [(lt[j], rng.integers(0, n_old, n_old), rng.integers(0, n_young, n_young)) for j in picks]
                    for f, ms in FAMS.items():
                        mem = rng.integers(0, len(ms), len(ix))
                        B[f][i] = np.mean([bc._auc(S[(t, ms[mm])].reindex(st[t][ds][0][io]).values,
                                                   S[(t, ms[mm])].reindex(st[t][ds][1][iy]).values)
                                           for (t, io, iy), mm in zip(ix, mem)])
                for f, ms in FAMS.items():
                    auc = np.mean([bc._auc(S[(t, m)].reindex(st[t][ds][0]).values, S[(t, m)].reindex(st[t][ds][1]).values)
                                   for t in lt for m in ms])
                    boot[(level, sex, ds, f)] = B[f]
                    rows.append(dict(level=level, sex=sex, dataset=ds, family=f, n_old=n_old, n_young=n_young, auc=auc,
                                     ci_lo=np.percentile(B[f], 2.5), ci_hi=np.percentile(B[f], 97.5)))
                bc.log(level, sex, ds, "old", n_old, "young", n_young)
    tab = pd.DataFrame(rows)
    # strong - balanced per dataset (independent resamples of the two levels, as in Amendment 15 comparison 2)
    d = []
    for sex in SEXES_X:
        for ds in (bc.DS1, bc.DS2):
            for f in FAMS:
                a = tab.set_index(["level", "sex", "dataset", "family"]).auc
                x = boot[("strong", sex, ds, f)] - boot[("balanced", sex, ds, f)]
                d.append(dict(sex=sex, dataset=ds, family=f, diff=a[("strong", sex, ds, f)] - a[("balanced", sex, ds, f)],
                              ci_lo=np.percentile(x, 2.5), ci_hi=np.percentile(x, 97.5)))
    dif = pd.DataFrame(d)
    tab.to_csv(OUT.with_suffix(".csv"), index=False)
    dif.to_csv(OUT.parent / (OUT.name + "_diff.csv"), index=False)
    md = ["# EXPLORATORY: Amendment 15 AUC by dataset (not pre-registered)", "",
          "Asked on 2026-12-13 after the primary results were seen. Linear probe, cached out-of-fold scores, "
          "4,000 bootstraps (draws and people). Supplement only.", "",
          "| Sex | Dataset | Method | Old / young people | AUC balanced [95 % CI] | AUC strong [95 % CI] | Strong - balanced [95 % CI] |",
          "|---|---|---|---|---|---|---|"]
    ti = tab.set_index(["level", "sex", "dataset", "family"])
    for r in dif.itertuples():
        b, s = ti.loc[("balanced", r.sex, r.dataset, r.family)], ti.loc[("strong", r.sex, r.dataset, r.family)]
        md.append(f"| {r.sex} | {r.dataset} | {r.family} | bal {b.n_old}/{b.n_young}, strong {s.n_old}/{s.n_young} | "
                  f"{b.auc:.3f} [{b.ci_lo:.3f}, {b.ci_hi:.3f}] | {s.auc:.3f} [{s.ci_lo:.3f}, {s.ci_hi:.3f}] | "
                  f"{r.diff:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] |")
    OUT.with_suffix(".md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    integration_check(tab, boot)


REF = "Each dataset alone (PCA 50)"
CHECK = config.TABLE_DIR / "blood_conf_explore_integration_check"


def integration_check(tab, boot):
    """Idea 2 (practical check): within each dataset, age AUC after integration minus the AUC of that dataset
    analysed alone (no integration needed), on the same bootstrap resamples (paired)."""
    ti = tab.set_index(["level", "sex", "dataset", "family"])
    rows = []
    for (level, sex, ds, f), r in ti.iterrows():
        if f == REF:
            continue
        x = boot[(level, sex, ds, f)] - boot[(level, sex, ds, REF)]
        rows.append(dict(level=level, sex=sex, dataset=ds, family=f, n_old=r.n_old, n_young=r.n_young, auc=r.auc,
                         auc_alone=ti.loc[(level, sex, ds, REF), "auc"], loss=r.auc - ti.loc[(level, sex, ds, REF), "auc"],
                         ci_lo=np.percentile(x, 2.5), ci_hi=np.percentile(x, 97.5), flagged=bool(np.percentile(x, 97.5) < 0)))
    c = pd.DataFrame(rows)
    c.to_csv(CHECK.with_suffix(".csv"), index=False)
    md = ["# EXPLORATORY: integration check by dataset (not pre-registered)", "",
          "Within each dataset: age AUC (old vs young, linear probe, out-of-fold) after integration minus the AUC of "
          "the same dataset analysed alone (PCA 50, no integration). Negative with a CI below 0 = integration removed "
          "age in that dataset (**flagged**). Paired bootstrap (4,000; draws and people). Asked on 2026-12-13 after "
          "the primary results were seen. Supplement only.", "",
          "| Level | Sex | Dataset | Old / young | Method | AUC integrated | AUC alone | Integrated - alone [95 % CI] |",
          "|---|---|---|---|---|---|---|---|"]
    for r in c[c.family != "scVI-Age v2, shuffled ages"].itertuples():
        mark = " **flagged**" if r.flagged else ""
        md.append(f"| {r.level} | {r.sex} | {r.dataset} | {int(r.n_old)}/{int(r.n_young)} | {r.family} | {r.auc:.3f} | "
                  f"{r.auc_alone:.3f} | {r.loss:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]{mark} |")
    CHECK.with_suffix(".md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
