"""Phase 2 H, skin arms (docs/p2_cellanova_combo_preregistration.md, written before this ran): CellANOVA's recovery on
top of the frozen scVI (10 seeds) and scCobra (3 seeds) Gur embeddings, then the frozen Gur women endpoint.

| Step | What | Output |
|---|---|---|
| embed | run_cellanova(cell_state = base embedding), same data, control pool and settings as cellanova_d10 | <data>/processed/embeddings_gur/cnova_on_<base>.npy |
| eval | p2_eval_common.evaluate (119-pair null, fixed-outcome bootstrap, iLISI) + retrained bootstrap (E3 draws) | results/tables/p2_cnova_combo_skin*.csv |

Usage (skin-main env, repo root): python scripts/p2_cnova_combo_skin.py {embed,eval} [--smoke] [--jobs 6]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config  # noqa: E402

GUR = "Gur_2022_external"
EMB = config.GUR_EMB
BASES = [f"scvi_seed{i}" for i in range(10)] + [f"sccobra_s{i}" for i in range(3)]
RUN_LIMIT_S = 3600


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def embed(smoke=False):
    from scipy.sparse.linalg import ArpackError

    from src import gpu_baselines as gb
    adata = ad.read_h5ad(config.GUR_DATA)
    adata.X = adata.X.tocsr()
    pool = json.loads((EMB / "cellanova_d10.json").read_text())["control_pool"]   # frozen pool, not recomputed
    names = np.load(EMB / "cellanova_d10.obs_names.npy", allow_pickle=True).astype(str)
    assert (adata.obs_names.values.astype(str) == names).all()
    if smoke:
        keep = adata.obs.groupby("dataset", observed=True).head(150).index
        adata = adata[keep].copy()
    for base in BASES[:1] if smoke else BASES:
        name = f"cnova_on_{base}" + ("_SMOKE" if smoke else "")
        if (EMB / f"{name}.npy").exists():
            log(name, "on disk")
            continue
        z0 = pd.DataFrame(np.load(EMB / f"{base}.npy"), index=names).reindex(adata.obs_names).values
        t0 = time.time()
        for attempt in range(6):
            if attempt:
                np.random.seed(attempt)
            try:
                z, _ = gb.run_cellanova(adata, n_pcs=10, control_pool=pool, cell_state=z0)
                break
            except ArpackError as e:
                log(name, "attempt", attempt, "ArpackError:", str(e)[:60])
        else:
            log(name, "FAILED after 6 attempts")
            continue
        sec = time.time() - t0
        np.save(EMB / f"{name}.npy", np.asarray(z, dtype=np.float32))
        np.save(EMB / f"{name}.obs_names.npy", np.asarray(adata.obs_names, dtype=str))
        (EMB / f"{name}.json").write_text(json.dumps({"method": name, "base": base, "control_pool": pool,
                                                      "seconds": sec, "attempt": attempt}))
        log(name, f"{sec:.0f}s, attempt {attempt}")
        if smoke:
            for f in EMB.glob(f"{name}.*"):
                f.unlink()                     # smoke output is thrown away (pre-registration)
            log("smoke ok, output deleted")
        elif sec > RUN_LIMIT_S:
            raise SystemExit(f"{name} took {sec:.0f}s > 1 h: arm dropped (pre-registration)")


FAMILIES = {
    "scVI": [f"scvi_seed{i}" for i in range(10)],
    "scCobra": [f"sccobra_s{i}" for i in range(3)],
    "CellANOVA (Harmony)": ["cellanova_d10"],
    "CellANOVA on scVI": [f"cnova_on_scvi_seed{i}" for i in range(10)],
    "CellANOVA on scCobra": [f"cnova_on_sccobra_s{i}" for i in range(3)],
}
COMPARE = [("CellANOVA on scVI", "scVI", "S1"), ("CellANOVA on scCobra", "scCobra", "S2"),
           ("CellANOVA on scVI", "CellANOVA (Harmony)", "S3")]


def evaluate_all(jobs=6):
    from joblib import Parallel, delayed

    import p2_eval_checks as pc
    from p2_eval_common import evaluate
    from src import gur
    a = ad.read_h5ad(config.GUR_DATA, backed="r")
    obs = gur.to_person_level(a.obs.copy())
    embs = {}
    for ms in FAMILIES.values():
        for m in ms:
            assert (np.load(EMB / f"{m}.obs_names.npy", allow_pickle=True).astype(str) == obs.index.values.astype(str)).all(), m
            embs[m] = np.load(EMB / f"{m}.npy")
    # 1) frozen endpoint: AUC, 119-pair p, fixed-outcome CIs (paired), iLISI
    t1, t2 = evaluate(obs, embs, FAMILIES, "scVI", prefix="p2_cnova_combo_skin",
                      extra_pairs=[(x, y) for x, y, _ in COMPARE if y != "scVI"], jobs=jobs)
    log("\n" + t1.round(3).to_string() + "\n\n" + t2.round(3).to_string())
    # 2) retrained bootstrap, E3 draws and engine (Gur cells of the 30 young/old people)
    pc.RAW.mkdir(parents=True, exist_ok=True)   # workers re-import p2_eval_checks: use its own RAW folder
    D = _design_for_retrain(pc, embs)
    draws = pc.boot_draws(D)
    res = Parallel(n_jobs=jobs, verbose=5)(delayed(pc.boot_task)(f, m, p, D, draws)
                                           for f, m in FAMILIES.items() for p in ("linear", "knn"))
    arr = {(f, p): x for f, p, x in res}
    rows = []
    for x, y, lab in COMPARE:
        for p in ("linear", "knn"):
            d = arr[(x, p)] - arr[(y, p)]
            fx = t2[(t2.comparison == f"{x} - {y}") & (t2.probe == p)].iloc[0]
            both = (fx.ci_low > 0 and np.nanquantile(d, .025) > 0) or (fx.ci_high < 0 and np.nanquantile(d, .975) < 0)
            rows.append(dict(id=lab, comparison=f"{x} - {y}", probe=p, diff=fx["diff"], fixed_ci_low=fx.ci_low,
                             fixed_ci_high=fx.ci_high, retrained_ci_low=np.nanquantile(d, .025),
                             retrained_ci_high=np.nanquantile(d, .975), counts=bool(both)))
    for f in FAMILIES:
        for p in ("linear", "knn"):
            rows.append(dict(id="family", comparison=f, probe=p, diff=np.nanmean(arr[(f, p)]),
                             retrained_ci_low=np.nanquantile(arr[(f, p)], .025),
                             retrained_ci_high=np.nanquantile(arr[(f, p)], .975)))
    out = pd.DataFrame(rows)
    out.to_csv(config.TABLE_DIR / "p2_cnova_combo_skin_compare.csv", index=False)
    log("\n" + out.round(3).to_string())


def _design_for_retrain(pc, embs):
    """p2_eval_checks.load() restricted to the families here: same people, cells and covariates, our embeddings."""
    from src import gur
    adata = ad.read_h5ad(config.GUR_DATA, backed="r")
    obs = gur.to_person_level(adata.obs.copy())
    g = obs.dataset.astype(str).values == GUR
    lab = obs[g].drop_duplicates("donor_key").set_index("donor_key")
    grp, sex = lab.age_group.astype(str), lab.sex.astype(str)
    old = np.sort(grp.index[grp == "old"].values)
    young_w = np.sort(grp.index[(grp == "young") & (sex == "female")].values)
    young_m = np.sort(grp.index[(grp == "young") & (sex != "female")].values)
    assert len(old) == 7 and len(young_w) == 17 and len(young_m) == 6
    og = obs[g]
    keep = np.isin(og.donor_key.astype(str).values, np.concatenate([young_w, young_m, old]))
    cells = og.index[keep]
    pos = pd.Series(np.arange(len(obs)), index=obs.index).reindex(cells).values
    return dict(dd=og.donor_key.astype(str).values[keep], old=old, young_w=young_w, young_m=young_m,
                embs={m: z[pos] for m, z in embs.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["embed", "eval"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    embed(args.smoke) if args.step == "embed" else evaluate_all(args.jobs)
