"""TRUE external test and old-men check (2026-12-08, expert review ideas 5 + 7).

So far Gur cells were part of the integration training data (transductive). Here scVI is trained on the Skin Explorer
cells ONLY, and new cohorts are projected through it as queries (scArches-style, scvi-tools load_query_data):

| Step | How |
|---|---|
| Reference | the 71,129 Skin Explorer cells of combined_hvg_gur.h5ad; scVI with the baseline settings (10 latent, 2 layers, NB, batch = dataset, batch size 512, early stopping); seeds 0-2 |
| Query projection | Gur (same 15,393 cells) and Theocharidis healthy people (Steele atlas; raw counts on our 3,000 HVG as for Gur; <= 500 cells per person; diabetic donors excluded) registered as new batches with load_query_data. The baseline scVI encoder does not take the batch as input and is frozen, so the query latent is the reference encoder applied to the new cells: nothing is learned from them |
| External test | embedding saved as scvi_refmap_s<k> (Skin Explorer + Gur rows) -> scored with gur_women_eval.py / gur_person_ci.py like every method |
| Old-men check | age probe (linear and kNN, metrics._classifier, balanced weights) trained on Gur young + old people in the projected space, applied unchanged to Theocharidis people (mean prediction per person). Reported: Spearman(score, age) over all, and score ~ age + male (does being a man shift the score?) |
Overlap: Skin Explorer "Theocharidis 2022" holds 3 of these people (H_donor_10 = S27, 34 F; H_donor_3 = S20, 74 M;
H_donor_6 = S23, 59 M; same age and sex): their cells were in the reference (no ages are used by scVI). Results are
given with and without them (column `in_reference`).
Outputs: <emb>/scvi_refmap_s<k>.npy, results/tables/refmap_theo_people.csv, refmap_theo_summary.csv
Usage: python scripts/refmap_external.py [--seeds 0 1 2]
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from src import config, gur, metrics  # noqa: E402

GUR = "Gur_2022_external"
ATLAS = Path.home() / "bmde521_data/external/steele/human_dermal_fibroblast_atlas.h5ad"
THEO = {"Theocharidis_2021": [f"S{i}" for i in range(18, 28)], "Theocharidis_2020": ["H1", "H2", "H3", "H4"]}
IN_REFERENCE = {"S27", "S20", "S23"}
EMB = config.GUR_EMB


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def theocharidis(genes):
    atlas = ad.read_h5ad(ATLAS)
    o = atlas.obs
    rows = []
    for author, donors in THEO.items():
        rows.append(o.index[(o.Author.astype(str) == author) & o["Donor identifier"].astype(str).isin(donors)])
    idx = np.concatenate(rows)
    raw = atlas.raw.to_adata()[idx]
    sym = pd.Series(raw.var_names).map(atlas.var["feature_name"].astype(str)).fillna(pd.Series(raw.var_names)).values
    col = pd.Series(np.arange(len(sym)), index=sym)
    G = sp.lil_matrix((len(sym), len(genes)))
    for j, g in enumerate(genes):
        if g in col.index:
            for i in np.atleast_1d(col[g]):
                G[i, j] = 1.0
    X = sp.csr_matrix(sp.csr_matrix(raw.X) @ G.tocsr())
    X.data = np.rint(X.data)
    oo = o.loc[idx]
    obs = pd.DataFrame(index=[f"theo_{i}" for i in idx])
    obs["person"] = oo["Donor identifier"].astype(str).values
    obs["dataset"] = (oo.Author.astype(str) + "_external").values
    obs["sex"] = oo.sex.astype(str).values
    obs["age"] = oo.Age.astype(str).str.extract(r"(\d+)")[0].astype(float).values
    obs["site"] = oo["Sample location"].astype(str).values
    keep = np.asarray(X.sum(1)).ravel() > 0
    a = ad.AnnData(X[keep], obs=obs[keep], var=pd.DataFrame(index=genes))
    rng = np.random.default_rng(config.SEED)
    pick = np.concatenate([i if len(i) <= 500 else rng.choice(i, 500, replace=False)
                           for i in a.obs.groupby("person").indices.values()])
    a = a[np.sort(pick)].copy()
    log(f"Theocharidis: {a.n_obs} cells, {a.obs.person.nunique()} people")
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--smoke", action="store_true", help="3,000 reference cells, 1 epoch, nothing saved")
    args = ap.parse_args()
    import scvi
    acc = "mps" if (not torch.cuda.is_available() and torch.backends.mps.is_available()) else "auto"
    full = ad.read_h5ad(config.GUR_DATA)
    full.X = sp.csr_matrix(full.X)
    is_g = (full.obs.dataset.astype(str) == GUR).values
    ref = full[~is_g].copy()
    if args.smoke:
        ref = ref[np.random.default_rng(0).choice(ref.n_obs, 3000, replace=False)].copy()
    gq = full[is_g].copy()
    theo = theocharidis(list(full.var_names))
    for a in (ref, gq, theo):
        a.obs["dataset"] = a.obs["dataset"].astype(str)
    obs_p = gur.to_person_level(full.obs)
    gobs = obs_p[is_g]
    rows, summ = [], []
    for k in args.seeds:
        name = f"scvi_refmap_s{k}"
        t = time.time()
        scvi.settings.seed = config.SEED + k
        r = ref.copy()
        scvi.model.SCVI.setup_anndata(r, batch_key="dataset")
        model = scvi.model.SCVI(r, n_latent=10, n_layers=2, gene_likelihood="nb")
        model.train(max_epochs=1 if args.smoke else None, early_stopping=not args.smoke, batch_size=512,
                    accelerator=acc)
        z_ref = model.get_latent_representation(r)
        lat = {}
        for qn, q in (("gur", gq), ("theo", theo)):
            qq = q.copy()
            scvi.model.SCVI.prepare_query_anndata(qq, model)
            qm = scvi.model.SCVI.load_query_data(qq, model)
            # scArches step: only the new batch parameters train (encoder and its batch norm frozen)
            qm.train(max_epochs=1 if args.smoke else 20, batch_size=512, accelerator=acc,
                     plan_kwargs={"weight_decay": 0.0})
            lat[qn] = qm.get_latent_representation(qq)
        if args.smoke:
            log("smoke: latents", z_ref.shape, lat["gur"].shape, lat["theo"].shape)
            return
        z = np.zeros((full.n_obs, 10), np.float32)
        z[~is_g], z[is_g] = z_ref, lat["gur"]
        np.save(EMB / f"{name}.npy", z)
        np.save(EMB / f"{name}.obs_names.npy", np.asarray(full.obs_names, dtype=str))
        log(f"{name}: trained + projected in {time.time() - t:.0f}s")

        # old-men check: probe trained on Gur young + old people, applied to Theocharidis
        grp = gobs.age_group.astype(str).values
        tr = np.isin(grp, ["young", "old"])
        y = (grp[tr] == "old").astype(int)
        d = gobs.donor_key.astype(str).values[tr]
        for probe in ("linear", "knn"):
            metrics.set_probe(probe)
            clf = metrics._fit_weighted(metrics._classifier(), lat["gur"][tr], y, metrics._balanced_weights(d, y))
            p = clf.predict_proba(lat["theo"])[:, 1]
            metrics.set_probe("linear")
            per = (theo.obs.assign(score=p).groupby("person")
                   .agg(score=("score", "mean"), age=("age", "first"), sex=("sex", "first"),
                        site=("site", "first"), cells=("score", "size")))
            per["in_reference"] = per.index.isin(list(IN_REFERENCE))
            for person, rw in per.iterrows():
                rows.append(dict(method=name, probe=probe, person=person, **rw.to_dict()))
            for subset, m in (("all", np.ones(len(per), bool)), ("not in reference", ~per.in_reference.values)):
                q = per[m]
                male = (q.sex == "male").astype(float).values
                D = np.c_[np.ones(len(q)), (q.age - q.age.mean()) / q.age.std(), male]
                beta, *_ = np.linalg.lstsq(D, q.score.values, rcond=None)
                summ.append(dict(method=name, probe=probe, subset=subset, n_people=len(q),
                                 n_old_men=int(((q.sex == "male") & (q.age >= 60)).sum()),
                                 spearman_score_age=spearmanr(q.score, q.age).statistic,
                                 coef_age_per_sd=beta[1], coef_male=beta[2],
                                 mean_score_old_men=q.score[(q.sex == "male") & (q.age >= 60)].mean(),
                                 mean_score_old_women=q.score[(q.sex == "female") & (q.age >= 60)].mean(),
                                 mean_score_under_60=q.score[q.age < 60].mean()))
            log(name, probe, {k2: (round(v, 3) if isinstance(v, float) else v) for k2, v in summ[-2].items()})
        pd.DataFrame(rows).to_csv(config.TABLE_DIR / "refmap_theo_people.csv", index=False)
        pd.DataFrame(summ).to_csv(config.TABLE_DIR / "refmap_theo_summary.csv", index=False)


if __name__ == "__main__":
    main()
