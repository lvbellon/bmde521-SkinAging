"""Shared Phase 2 evaluation of Gur embeddings (fibroblast-only integration, scGALA booster). 2026-12-15.

Frozen main endpoint (Gur women, 17 young vs 7 old, leave-pair-out donor AUC, linear + kNN), plus:
| Part | How |
|---|---|
| pair outcomes | 17 x 7 matrix per embedding x probe (p2_eval_checks.Engine; verified identical to the frozen code) |
| p | 119-pair null, 200 within-women permutations (same permutation seeds as p2_eval_checks) |
| CI | 4,000 person bootstraps with fixed pair outcomes; families resample seeds (as gur_person_ci.py) |
| differences | vs a reference family (paired over people), and vs the frozen full-tissue family when given |
| continuous age | metrics.age_regression_permutation, 53 people, ages permuted within sex (200), first member of each family |
| mixing | iLISI (scib_metrics.ilisi_knn, 90 neighbours, scaled) on all cells; Gur mixing = share of each Gur cell's 30 NN from other datasets |
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from p2_eval_checks import Engine, labels, perm_sets, MAIN_TABLES  # noqa: E402
from src import config, metrics  # noqa: E402

GUR = "Gur_2022_external"
N_BOOT = 4000


def gur_design(obs):
    g = obs.dataset.astype(str).values == GUR
    lab = obs[g].drop_duplicates("donor_key").set_index("donor_key")
    grp, sex = lab.age_group.astype(str), lab.sex.astype(str)
    old = np.sort(grp.index[grp == "old"].values)
    young_w = np.sort(grp.index[(grp == "young") & (sex == "female")].values)
    young_m = np.sort(grp.index[(grp == "young") & (sex != "female")].values)
    yo = np.concatenate([young_w, young_m, old])
    rows = np.where(g & np.isin(obs.donor_key.astype(str).values, yo))[0]
    return dict(rows=rows, dd=obs.donor_key.astype(str).values[rows], old=old, young_w=young_w,
                young_m=young_m, sex=sex)


def _one(name, z_all, D, perms, probe):
    metrics.set_probe(probe)
    E = Engine(z_all[D["rows"]], D["dd"])
    lab = labels(D, set(D["old"]))
    mult = {p: 1 for p in E.people}
    M = np.array([[E.pair(a, b, lab, mult) for b in D["old"]] for a in D["young_w"]])
    women = np.concatenate([D["young_w"], D["old"]])
    nl = []
    for o in perms:
        lb = labels(D, set(o))
        nl.append(np.mean([E.pair(a, b, lb, mult) for a in np.setdiff1d(women, o) for b in o]))
    return name, probe, M, np.array(nl)


def _spearman(name, z_all, obs, sex):
    groups = metrics.eligible_groups(obs, [GUR])
    reg = metrics.age_regression_permutation(obs, z_all, groups, GUR, n_perm=200, strata=sex)
    ob = reg[reg.observed].iloc[0].spearman
    nl = reg[~reg.observed].spearman.values
    return name, ob, ((nl >= ob - 1e-12).sum() + 1) / (len(nl) + 1)


def _mixing(name, z_all, batches):
    import scib_metrics
    from scib_metrics.nearest_neighbors import pynndescent
    nn = pynndescent(np.asarray(z_all, dtype=np.float32), n_neighbors=90, random_state=0, n_jobs=1)
    il = float(scib_metrics.ilisi_knn(nn, batches, scale=True))
    g = batches == GUR
    gm = float((batches[nn.indices[g, 1:31]] != GUR).mean())
    return name, il, gm


def _boot(Ms, D, rng_seed):
    """Ms: list of 17x7 matrices (family members). Returns N_BOOT family AUCs (people + seeds resampled)."""
    rng = np.random.default_rng(rng_seed)
    ny, no = Ms[0].shape
    iy = rng.integers(ny, size=(N_BOOT, ny))
    io = rng.integers(no, size=(N_BOOT, no))
    pick = rng.integers(len(Ms), size=(N_BOOT, len(Ms)))
    out = np.empty(N_BOOT)
    for b in range(N_BOOT):
        out[b] = np.mean([Ms[k][iy[b]][:, io[b]].mean() for k in pick[b]])
    return out


def evaluate(obs, embs, families, reference_family, full_tissue=None, jobs=6, prefix="p2_fibro", extra_pairs=()):
    """families: {family: [embedding names]}; full_tissue: {family: [frozen names in results/tables/gur_pairs]}."""
    D = gur_design(obs)
    perms = perm_sets(D)
    batches = np.asarray(obs.dataset.astype(str).to_numpy(), dtype=object)   # plain array (pandas may give Arrow strings)
    cache = config.TABLE_DIR / "p2_cache" / prefix
    cache.mkdir(parents=True, exist_ok=True)
    todo = [(n, p) for n in embs for p in ("linear", "knn") if not (cache / f"{n}__{p}.npz").exists()]
    for n, p, m, nl in Parallel(n_jobs=jobs, verbose=5)(delayed(_one)(n, embs[n], D, perms, p) for n, p in todo):
        np.savez(cache / f"{n}__{p}.npz", M=m, NL=nl)
    res = []
    for n in embs:
        for p in ("linear", "knn"):
            f = np.load(cache / f"{n}__{p}.npz")
            res.append((n, p, f["M"], f["NL"]))
    M = {(n, p): m for n, p, m, _ in res}
    NL = {(n, p): nl for n, p, _, nl in res}
    firsts = [v[0] for v in families.values() if v[0] in embs and not v[0].startswith("reference")]
    sp = Parallel(n_jobs=jobs)(delayed(_spearman)(n, embs[n], obs, D["sex"]) for n in firsts)
    sp = {n: (r, p) for n, r, p in sp}
    mix = Parallel(n_jobs=jobs)(delayed(_mixing)(n, embs[n], batches)
                                for n in embs if not n.startswith("reference"))
    mix = {n: (il, gm) for n, il, gm in mix}

    rows, boots = [], {}
    for fam, members in families.items():
        for p in ("linear", "knn"):
            Ms = [M[(m, p)] for m in members]
            b = _boot(Ms, D, 7)            # same seed -> same people draws for every family (paired)
            boots[(fam, p)] = b
            auc = np.mean([x.mean() for x in Ms])
            nl = np.mean([NL[(m, p)] for m in members], axis=0)
            rows.append(dict(family=fam, probe=p, n_seeds=len(members), auc=auc, ci_low=np.quantile(b, .025),
                             ci_high=np.quantile(b, .975), null_mean=nl.mean(),
                             p=((nl >= auc - 1e-12).sum() + 1) / (len(nl) + 1),
                             spearman=sp.get(members[0], (np.nan,))[0] if p == "linear" else np.nan,
                             spearman_p=sp.get(members[0], (np.nan, np.nan))[1] if p == "linear" else np.nan,
                             iLISI=np.mean([mix[m][0] for m in members if m in mix]) if members[0] in mix else np.nan,
                             gur_mixing=np.mean([mix[m][1] for m in members if m in mix]) if members[0] in mix
                             else np.nan))
    diffs = []
    for fam in families:
        for p in ("linear", "knn"):
            if fam != reference_family:
                d = boots[(fam, p)] - boots[(reference_family, p)]
                diffs.append(dict(comparison=f"{fam} - {reference_family}", probe=p, diff=d.mean(),
                                  ci_low=np.quantile(d, .025), ci_high=np.quantile(d, .975), p_le_0=(d <= 0).mean()))
            if full_tissue and fam in full_tissue:
                Mf = [np.load(MAIN_TABLES / "gur_pairs" / f"{m}__{p}.npy") for m in full_tissue[fam]]
                bf = _boot(Mf, D, 7)
                d = boots[(fam, p)] - bf
                diffs.append(dict(comparison=f"{fam}: this setting - full tissue", probe=p, diff=d.mean(),
                                  ci_low=np.quantile(d, .025), ci_high=np.quantile(d, .975), p_le_0=(d <= 0).mean()))
    for fa, fb in extra_pairs:          # pre-registered extra comparisons, paired over people
        for p in ("linear", "knn"):
            d = boots[(fa, p)] - boots[(fb, p)]
            diffs.append(dict(comparison=f"{fa} - {fb}", probe=p, diff=d.mean(), ci_low=np.quantile(d, .025),
                              ci_high=np.quantile(d, .975), p_le_0=(d <= 0).mean()))
    t1, t2 = pd.DataFrame(rows), pd.DataFrame(diffs)
    t1.to_csv(config.TABLE_DIR / f"{prefix}.csv", index=False)
    t2.to_csv(config.TABLE_DIR / f"{prefix}_diff.csv", index=False)
    return t1, t2
