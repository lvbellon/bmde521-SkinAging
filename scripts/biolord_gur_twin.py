"""biolord counterfactual-ageing twin on Gur fibroblasts (option B, 2026-12-06; compare with mrvi_gur_twin.py).

biolord (Piran et al. 2024) disentangles KNOWN attributes (here: age, sex, subtype, log cells, log UMI) from an
unknown per-cell part and decodes any combination, so a cell can be "re-aged" directly. Unlike MrVI it SEES age while
training, so (1) a shuffled-age null needs retraining and (2) with 53 people, each with one age, the age network can
learn person identity instead of age (the memorisation seen in scCobra-Age). Both are tested here.

| Stage | How | Pass criterion |
|---|---|---|
| `full` | one model on all 53 people (balanced design: one sample per person, <= 150 cells; log-normalised, normal likelihood) with real ages + `--shuffles` models with within-sex shuffled ages. Readout: every cell decoded at age 30 and at age 70 (rest unchanged); mean difference per subtype = counterfactual age direction. Agreement with the Gur pseudobulk age t (person level, age + sex; `external_gur_gene_effects.csv`), Spearman over shared genes, all cells | real Spearman above every shuffle (as MrVI: 0.40-0.43 vs ~0) |
| `heldout` | as `mrvi_gur_twin.py` (same folds, observed deviations, score): per fold, train on the training people; slope = decoded(age + 1 SD) - decoded(age) per subtype; null = `--shuffles` retrains per fold | real score above the shuffled-age null |

Outputs (results/tables/): biolord_gur_full.csv (seed, run, spearman_vs_pseudobulk, spearman_vs_mrvi),
biolord_gur_twin.csv (seed, twin=biolord, score real, null mean / sd, z, p), biolord_gur_twin_people.csv.
Models: <data>/models/biolord_gur/. Environment: ~/.venvs/biolord (separate from skin-main).

Usage: python scripts/biolord_gur_twin.py --stage full [--seed 0] [--shuffles 5] [--epochs 200]
       python scripts/biolord_gur_twin.py --stage heldout [--seed 0] [--shuffles 5]
"""
import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402

_spec = importlib.util.spec_from_file_location("mrvi_gur_twin", Path(__file__).with_name("mrvi_gur_twin.py"))
tw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tw)
mr = tw.mr

T = config.TABLE_DIR
MODELS = config.DATA_DIR / "models" / "biolord_gur"
ORDERED = ["age_std", "log_cells_std", "log_umi_std"]
CATEG = ["sex", "subtype"]
MODULE = dict(n_latent_attribute_categorical=4, n_latent_attribute_ordered=16, gene_likelihood="normal",
              reconstruction_penalty=1e2, unknown_attribute_penalty=1e1, unknown_attribute_noise_param=1e-1,
              decoder_width=512, decoder_depth=4)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def prepare(a, ages, train):
    """Log-normalise; standardise ordered attributes on the training people. `ages`: person -> age (maybe shuffled)."""
    import scanpy as sc
    b = a.copy()
    b.layers["counts"] = b.X.copy()
    sc.pp.normalize_total(b, target_sum=1e4)
    sc.pp.log1p(b)
    b.obs["sex"] = b.obs.sex.astype(str).astype("category")
    b.obs["subtype"] = b.obs.subtype.astype(str).astype("category")
    people = b.obs.drop_duplicates("person").set_index("person")
    stats = {}
    for col, src in [("age_std", ages), ("log_cells_std", people.log_cells), ("log_umi_std", people.log_umi)]:
        mu, sd = src.loc[train].mean(), src.loc[train].std()
        b.obs[col] = ((b.obs.person.map(src).astype(float) - mu) / sd).values.astype(np.float32)
        stats[col] = (mu, sd)
    return b, stats


def train_model(b, seed, epochs, out):
    import biolord
    import scvi
    scvi.settings.seed = seed
    if (out / "model.pt").exists():
        return biolord.Biolord.load(str(out), adata=b)
    biolord.Biolord.setup_anndata(b, ordered_attributes_keys=ORDERED, categorical_attributes_keys=CATEG)
    m = biolord.Biolord(b, n_latent=32, module_params=dict(MODULE, seed=seed))
    # biolord 0.0.3 reads self.latent_lr before setting it when attribute_nn_lr / _wd are None: pass its defaults
    m.train(max_epochs=epochs, batch_size=256, early_stopping=False,
            plan_kwargs=dict(attribute_nn_lr=1e-4, attribute_nn_wd=1e-4),
            enable_checkpointing=False)  # scvi 1.5 checkpoint NaN check expects a loss; biolord returns none
    m.save(str(out), overwrite=True)
    return m


def decode_at(m, b, age_std_value):
    """Decoded mean log-expression of every cell with age_std set to a value (array per cell or scalar)."""
    import torch
    ds = m.get_dataset(b)
    v = torch.as_tensor(np.broadcast_to(age_std_value, (b.n_obs,)).astype(np.float32)).reshape(ds["age_std"].shape)
    ds = {k: t.to(m.device) for k, t in ds.items()}
    ds["age_std"] = v.to(m.device)
    with torch.no_grad():
        mu, _ = m.module.get_expression(ds)
    return mu.cpu().numpy()


def direction(m, b, lo, hi):
    """Counterfactual difference decoded(hi) - decoded(lo) (standardised ages), mean per subtype and all cells."""
    d = pd.DataFrame(decode_at(m, b, hi) - decode_at(m, b, lo), index=b.obs_names, columns=b.var_names)
    per = d.groupby(b.obs.subtype.values, observed=True).mean()
    per.loc["all cells"] = d.mean()
    return per


def stage_full(args, a):
    people = a.obs.drop_duplicates("person").set_index("person")[["age", "sex"]].astype({"sex": str})
    allp = list(people.index)
    gur_t = pd.read_csv(T / "external_gur_gene_effects.csv", index_col=0)["t_age"]
    mz = pd.read_csv(T / "mrvi_gur_age_genes.csv")
    mz = mz[mz.subtype == "all cells"].set_index("gene").z_mean
    rng = np.random.default_rng(config.SEED + 2000 + args.seed)
    rows = []
    for run in ["real"] + [f"shuffled_{i}" for i in range(args.shuffles)]:
        ages = people.age if run == "real" else mr.within_sex_perm(people, rng)
        b, st = prepare(a, ages, allp)
        mu, sd = st["age_std"]
        m = train_model(b, args.seed, args.epochs, MODELS / f"full_{run}_seed{args.seed}")
        dirn = direction(m, b, (30 - mu) / sd, (70 - mu) / sd).loc["all cells"]
        sh = gur_t.index.intersection(dirn.index)
        shm = mz.index.intersection(dirn.index)
        rows.append(dict(seed=args.seed, run=run, n_genes=len(sh),
                         spearman_vs_pseudobulk=spearmanr(dirn[sh], gur_t[sh]).statistic,
                         spearman_vs_mrvi=spearmanr(dirn[shm], mz[shm]).statistic,
                         mean_abs_effect=float(dirn.abs().mean())))
        log(run, {k: round(v, 3) for k, v in rows[-1].items() if isinstance(v, float)})
    res = pd.DataFrame(rows)
    write(res, "biolord_gur_full", args.seed)
    print(res.round(3).to_string(index=False))


def stage_heldout(args, a):
    people = a.obs.drop_duplicates("person").set_index("person")[["age", "sex", "log_cells", "log_umi"]]
    people = people.astype({"sex": str})
    subtypes = sorted(a.obs.subtype.unique())
    genes_all = pd.Index(a.var_names)
    genes = genes_all[np.argsort(np.asarray(a.X.mean(0)).ravel())[::-1][:tw.N_GENES]]
    pb, n = tw.pseudobulk(a, genes_all)
    folds = tw.make_folds(people, args.folds, args.seed)          # same folds as the MrVI twin
    rng = np.random.default_rng(config.SEED + 3000 + args.seed)
    tot, null = [0.0, 0.0], np.zeros((args.shuffles, 2))
    rows_people = []
    for f in range(args.folds):
        test, train = list(folds.index[folds == f]), list(folds.index[folds != f])
        a_tr = a[a.obs.person.isin(train).values].copy()
        sd_age = people.loc[train, "age"].std()
        w_of = {p: abs((people.at[p, "age"] - people.loc[train, "age"].mean()) / sd_age) for p in test}
        for run in ["real"] + [f"shuffled_{i}" for i in range(args.shuffles)]:
            ages = people.age.copy()
            if run != "real":
                ages.loc[train] = mr.within_sex_perm(people.loc[train], rng).values
            b, _ = prepare(a_tr, ages, train)
            m = train_model(b, args.seed, args.epochs, MODELS / f"fold{f}_{run}_seed{args.seed}")
            per = direction(m, b, 0.0, 1.0)                     # per 1 SD of age = slope, as in the MrVI twin
            # the twin scores log CPM deviations; decoded values are log(1e4-normalised): same scale up to a constant
            slopes = {st: per.loc[st] for st in subtypes if st in per.index}
            _, sc = tw.score(slopes, pb, n, people, train, test, genes)
            w = np.array([w_of[p] for p in sc.index])
            if run == "real":
                tot[0] += float(np.sum(sc.values * w))
                tot[1] += float(np.sum(w))
                rows_people += [dict(seed=args.seed, fold=f, person=p, age=people.at[p, "age"], twin="biolord",
                                     score=v) for p, v in sc.items()]
            else:
                null[int(run.split("_")[1])] += [float(np.sum(sc.values * w)), float(np.sum(w))]
        log(f"fold {f} done; running real score {tot[0] / tot[1]:.3f}")
    r = tot[0] / tot[1]
    nl = null[:, 0] / null[:, 1]
    res = pd.DataFrame([dict(seed=args.seed, twin="biolord", score_real=r, null_mean=nl.mean(), null_sd=nl.std(),
                             z=(r - nl.mean()) / nl.std(), p=(1 + (nl >= r).sum()) / (1 + len(nl)),
                             n_people=len(people), n_null=args.shuffles)])
    write(res, "biolord_gur_twin", args.seed)
    write(pd.DataFrame(rows_people), "biolord_gur_twin_people", args.seed)
    print(res.round(3).to_string(index=False))


def write(tab, name, seed):
    fp = T / f"{name}.csv"
    old = pd.read_csv(fp) if fp.exists() else pd.DataFrame(columns=tab.columns)
    old = old[old.seed != seed] if len(old) else old
    pd.concat([old, tab]).sort_values("seed", kind="stable").to_csv(fp, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["full", "heldout"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shuffles", type=int, default=5)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=200)
    args = ap.parse_args()
    MODELS.mkdir(parents=True, exist_ok=True)
    a = mr.load_design("balanced")
    (stage_full if args.stage == "full" else stage_heldout)(args, a)


if __name__ == "__main__":
    main()
