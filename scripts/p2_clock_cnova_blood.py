"""Phase 2 Q1: GTEx blood clock on RAW / CellANOVA-corrected / denoised-only expression in the blood confounding
benchmark. See docs/p2_clock_cnova_blood_preregistration.md.

Run from the repo root (skin-main env):
  python scripts/p2_clock_cnova_blood.py embed <tag> [<tag> ...]   # person matrices per arm (resumable)
  python scripts/p2_clock_cnova_blood.py score                      # clock + AUCs + bootstrap + verdict
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import blood_confounding as bc  # noqa: E402

Q1 = bc.CONF / "clock_q1"
OUT = ROOT / "results" / "tables"
TAGS = [bc.tag(lv, dr) for lv in bc.LEVELS for dr in bc.DRAWS]
ARMS = ("RAW", "CELLANOVA", "DENOISE")
N_BOOT, MARGIN = 2000, -0.05
GTEX = Path.home() / "bmde521_data" / "external" / "gtex"


def person_mean(E, person, people):
    """Mean per-cell linear expression per person (rows in `people` order)."""
    df = pd.DataFrame(E, copy=False)
    df["_p"] = person
    return df.groupby("_p").mean().reindex(people).values


def embed(t):
    import scanpy as sc
    from scipy.sparse.linalg import ArpackError
    from sklearn.decomposition import PCA

    from src import gpu_baselines as gb
    Q1.mkdir(parents=True, exist_ok=True)
    a, p = bc.load_subsample(t)
    person = a.obs.person.astype(str).values
    people = p.person.astype(str).values
    genes = a.var_names.astype(str).values
    det = np.asarray((a.X > 0).mean(0)).ravel()
    meta_f = Q1 / f"{t}_meta.json"
    if not meta_f.exists():
        meta_f.write_text(json.dumps({"genes": list(genes), "detected": det.tolist(), "people": list(people)}))

    f = Q1 / f"{t}_RAW.npy"
    if not f.exists():
        b = sc.AnnData(a.X.astype(np.float32))
        sc.pp.normalize_total(b, target_sum=1e4)
        np.save(f, person_mean(b.X.toarray(), person, people))
        bc.log(t, "RAW done")

    f = Q1 / f"{t}_DENOISE.npy"
    if not f.exists():
        t0 = time.time()
        b = sc.AnnData(a.X.astype(np.float32))
        sc.pp.normalize_total(b, target_sum=1e5)
        sc.pp.log1p(b)
        X = b.X.toarray()
        mu, sd = X.mean(0), X.std(0, ddof=1)
        sd[sd == 0] = 1
        Z = (X - mu) / sd
        del X
        R = PCA(70, svd_solver="randomized", random_state=0).fit(Z)
        L = np.clip(R.inverse_transform(R.transform(Z)) * sd + mu, 0, None)       # log1p per 1e5
        del Z
        E = np.expm1(L) / 10.0                                                    # linear, per 1e4
        np.save(f, person_mean(E, person, people))
        bc.log(t, "DENOISE done", f"{time.time() - t0:.0f}s", "explained", round(float(R.explained_variance_ratio_.sum()), 3))

    fp = p.set_index("person")
    order = [int(x) for x in os.environ["Q1_FOLDS"].split(",")] if os.environ.get("Q1_FOLDS") else range(bc.FOLDS)
    for fold in order:                       # Q1_FOLDS: scheduling only (parallel workers), same computation
        ff = Q1 / f"{t}_CELLANOVA_f{fold}.npy"
        if ff.exists() or (Q1 / f"{t}_CELLANOVA_f{fold}.FAILED").exists():
            continue
        pool = sorted(fp.index[(fp.r0 != fold) & (fp.age_group == "young")].astype(str))
        test = fp.index[fp.r0 == fold].astype(str).values
        b = a.copy()
        b.obs = b.obs[["person"]].copy()
        b.obs["dataset"] = b.obs.person.astype(str)                              # integrate_key = person
        t0, X = time.time(), None
        for attempt in range(6):
            if attempt:
                np.random.seed(attempt)
            try:
                _, _, X = gb.run_cellanova(b, n_pcs=10, control_pool=pool, return_denoised=True,
                                           denoised_lognorm=True)
                break
            except ArpackError as e:
                bc.log(t, f"f{fold}", "attempt", attempt, "ArpackError:", str(e)[:60])
        if X is None:
            (Q1 / f"{t}_CELLANOVA_f{fold}.FAILED").write_text("ArpackError after 6 attempts")
            bc.log(t, f"f{fold}", "FAILED")
            continue
        keep = np.isin(person, test)
        np.save(ff, person_mean(np.expm1(X[keep]), person[keep], test))
        np.save(Q1 / f"{t}_CELLANOVA_f{fold}_people.npy", test)
        bc.log(t, f"f{fold}", f"{time.time() - t0:.0f}s", "attempts", attempt + 1, "pool", len(pool))
    bc.log(t, "EMBED DONE")


def load_arm(t, arm, people):
    if arm != "CELLANOVA":
        return np.load(Q1 / f"{t}_{arm}.npy")
    M = np.full((len(people), len(json.loads((Q1 / f"{t}_meta.json").read_text())["genes"])), np.nan)
    pos = {q: i for i, q in enumerate(people)}
    for fold in range(bc.FOLDS):
        ff = Q1 / f"{t}_CELLANOVA_f{fold}.npy"
        if not ff.exists():
            return None
        ids = np.load(Q1 / f"{t}_CELLANOVA_f{fold}_people.npy", allow_pickle=True)
        M[[pos[q] for q in ids]] = np.load(ff)
    return M


def score():
    sys.path.insert(0, str(Path.home() / "bmde521_wt" / "transfer-clock" / "tools" / "transferclock" / "src"))
    from transferclock import SourceClock, read_gtex
    src, gm = read_gtex(GTEX / "gene_reads_2017-06-05_v8_whole_blood.gct.gz",
                        GTEX / "GTEx_Analysis_v8_Annotations_SubjectPhenotypesDS.txt")
    rng = np.random.default_rng(2029)
    rows, boots = [], {}
    for t in TAGS:
        meta = json.loads((Q1 / f"{t}_meta.json").read_text())
        genes, people = np.array(meta["genes"]), np.array(meta["people"])
        cg = [g for g, d in zip(genes, meta["detected"]) if d >= 0.05 and g in src.columns]
        clock = SourceClock(model="ridge").fit(src, gm.age.values, pd.Index(cg))
        gi = [list(genes).index(g) for g in clock.genes]
        p = bc.people(t)
        p["person"] = p.person.astype(str)
        sc_ = {}
        for arm in ARMS:
            M = load_arm(t, arm, people)
            if M is None:
                continue
            sc_[arm] = pd.Series(clock.transfer(pd.DataFrame(M[:, gi], index=people, columns=clock.genes),
                                                standardise="quantile"), index=people)
        strata = {sx: bc.strata_index(p, sx) for sx in ("female", "male")}
        # bootstrap index draws, shared by all arms of this subsample
        B = [{sx: {ds: (rng.integers(0, len(o), len(o)), rng.integers(0, len(y), len(y)))
                   for ds, (o, y) in strata[sx].items()} for sx in strata} for _ in range(N_BOOT)]
        for arm, s in sc_.items():
            auc = {sx: bc.within_auc(s, strata[sx]) for sx in strata}
            rows.append(dict(tag=t, level=t.split("_")[0], arm=arm, clock_genes=len(clock.genes),
                             female=auc["female"], male=auc["male"], both=(auc["female"] + auc["male"]) / 2))
            boots[(t, arm)] = np.array([(bc.within_auc(s, strata["female"], b["female"]) +
                                         bc.within_auc(s, strata["male"], b["male"])) / 2 for b in B])
        bc.log(t, {r["arm"]: round(r["both"], 3) for r in rows if r["tag"] == t})
    A = pd.DataFrame(rows)
    A.to_csv(OUT / "p2_clockq1_auc.csv", index=False)
    out, verdict = [], {}
    for lv in bc.LEVELS:
        tags = [t for t in TAGS if t.startswith(lv)]
        for a1, a2 in (("CELLANOVA", "RAW"), ("CELLANOVA", "DENOISE"), ("DENOISE", "RAW")):
            ok = [t for t in tags if (t, a1) in boots and (t, a2) in boots]
            if len(ok) < 3:
                out.append(dict(level=lv, contrast=f"{a1}-{a2}", draws=len(ok), status="not run"))
                continue
            sub = A[A.tag.isin(ok)].set_index(["tag", "arm"])
            d = np.mean([sub.loc[(t, a1), "both"] - sub.loc[(t, a2), "both"] for t in ok])
            bd = np.mean([boots[(t, a1)] - boots[(t, a2)] for t in ok], axis=0)
            lo, hi = np.percentile(bd, [2.5, 97.5])
            row = dict(level=lv, contrast=f"{a1}-{a2}", draws=len(ok), diff=d, lo=lo, hi=hi,
                       auc_a=sub.xs(a1, level="arm").both.mean(), auc_b=sub.xs(a2, level="arm").both.mean())
            for sx in ("female", "male"):
                row[f"diff_{sx}"] = np.mean([sub.loc[(t, a1), sx] - sub.loc[(t, a2), sx] for t in ok])
            if a1 == "CELLANOVA" and a2 == "RAW":
                row["status"] = "keeps" if lo > MARGIN else ("loses" if hi < 0 else "inconclusive")
                verdict[lv] = row["status"]
            out.append(row)
    C = pd.DataFrame(out)
    C.to_csv(OUT / "p2_clockq1_contrasts.csv", index=False)
    st = [verdict.get(lv, "not run") for lv in bc.LEVELS]
    overall = ("contradicted" if "loses" in st else "confirmed in blood" if all(s == "keeps" for s in st)
               else "inconclusive")
    (OUT / "p2_clockq1_verdict.json").write_text(json.dumps({"levels": dict(zip(bc.LEVELS, st)), "overall": overall},
                                                            indent=1))
    pd.set_option("display.width", 220)
    bc.log("\n" + C.round(3).to_string())
    bc.log("VERDICT", dict(zip(bc.LEVELS, st)), overall)


if __name__ == "__main__":
    os.chdir(ROOT)
    if sys.argv[1] == "embed":
        for t in sys.argv[2:]:
            embed(t)
    else:
        score()
