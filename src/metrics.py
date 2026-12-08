"""Evaluation metrics for every integration method (code_agent_handoff.md, section 7).

| Part | Function | Question |
|---|---|---|
| Batch mixing + cell-type quality | `scib_table` | Does the method mix datasets and keep cell types? (scib-metrics) |
| Age signal | `age_signal` | Can young vs old be predicted from the embedding, within one dataset and one cell type, for donors the classifier did not see? |
| Negative control | `age_signal(..., shuffle=True)` | Same, with donor ages shuffled inside each dataset (should be ~0.5) |
| Positive control | `reference_embeddings` | Each wide-age dataset alone, without integration (PCA of that dataset only) |
| Calibrated age-signal score | `calibrated_score` | (S_method - S_shuffled) / (S_reference - S_shuffled) |

Age-signal design (why it looks like this):
- **Within dataset**: dataset effects cannot help, because all cells of one fit come from one dataset.
- **Within cell type**: a change of cell-type proportions with age cannot be counted as age signal.
- **Held-out donors**: one young + one old donor are held out at a time. "all_donors" repeats this for every
  young x old pair (for methods that never saw age labels); "test_donors" uses only the fixed test pair
  (needed later for scVI-Age / scCobra-Age, which train on age labels). Leave-ONE-donor-out is not used: it
  makes the training set unbalanced against the held-out donor's age group and pushes the AUC below 0.5.
- **Training weights**: each donor counts equally (cells weighted 1 / n_cells of the donor), and young and old
  count equally (so the classifier has no prior towards one age group).
- **AUC** (area under the ROC curve) of young vs old on the cells of the held-out pair, mean over pairs.
  0.5 = no age signal. "donor_auc" = fraction of pairs where the old donor gets the higher mean prediction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config

BATCH_KEY = "dataset"
LABEL_KEY = "cell_type"
DROP_LABELS = ["Unknown"]
MIN_CELLS_PER_DONOR = 10   # a donor enters a (dataset, cell type) fit only with >= 10 cells
MIN_DONORS_PER_GROUP = 2   # a (dataset, cell type) needs >= 2 young and >= 2 old such donors


# ------------------------------------------------------------- batch mixing + cell-type quality
def scib_table(obs: pd.DataFrame, embeddings: dict[str, np.ndarray], unintegrated: str = "unintegrated_pca",
               n_jobs: int = -1) -> pd.DataFrame:
    """scib-metrics Benchmarker on the given cells (rows of every embedding = rows of `obs`).
    Returns one row per method; raw (not min-max scaled) metric values plus the scib aggregates."""
    import anndata as ad
    from scib_metrics.benchmark import Benchmarker

    keep = ~obs[LABEL_KEY].astype(str).isin(DROP_LABELS).values
    a = ad.AnnData(np.zeros((keep.sum(), 1), dtype=np.float32), obs=obs.loc[keep, [BATCH_KEY, LABEL_KEY]].copy())
    for k in a.obs:
        a.obs[k] = a.obs[k].astype(str).astype("category")
    for name, z in embeddings.items():
        a.obsm[name] = np.asarray(z[keep], dtype=np.float32)
    bm = Benchmarker(a, batch_key=BATCH_KEY, label_key=LABEL_KEY, embedding_obsm_keys=list(embeddings),
                     pre_integrated_embedding_obsm_key=unintegrated, n_jobs=n_jobs, progress_bar=False)
    bm.benchmark()
    res = bm.get_results(min_max_scale=False)
    return res.drop(index="Metric Type", errors="ignore").apply(pd.to_numeric, errors="coerce")


# ------------------------------------------------------------- age signal
def _donor_weights(donors: np.ndarray) -> np.ndarray:
    _, inv, counts = np.unique(donors, return_inverse=True, return_counts=True)
    return 1.0 / counts[inv]


def _balanced_weights(donors: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Each donor counts equally, and the two age groups count equally."""
    w = _donor_weights(donors)
    for c in (0, 1):
        m = y == c
        w[m] /= len(np.unique(donors[m]))
    return w


PROBE = "linear"   # age probe: "linear" (logistic regression, the default everywhere), "hgb" or "knn" (nonlinear checks)
KNN_K = 30


def set_probe(kind: str) -> None:
    """Switch the age probe used by `age_signal` / `_pair_auc` (scripts/nonlinear_probe.py)."""
    global PROBE
    if kind not in ("linear", "hgb", "knn"):
        raise ValueError(kind)
    PROBE = kind


def hgb_params() -> dict:
    """Gradient-boosted trees, kept small and regularised (few donors per fit); deterministic (no early-stopping
    split)."""
    return dict(max_iter=100, learning_rate=0.1, max_leaf_nodes=15, min_samples_leaf=50, l2_regularization=1.0,
                early_stopping=False, random_state=config.SEED)


class WeightedKNN(BaseEstimator):
    """k-nearest-neighbour probe that respects the sample weights of the other probes (each donor and each age group
    counts equally): the score of a cell = weighted mean of the targets of its k nearest training cells. Classifier
    (targets 0/1 -> predict_proba) or regressor (continuous targets -> predict). Use after StandardScaler."""

    def __init__(self, k: int = KNN_K):
        self.k = k

    def fit(self, X, y, sample_weight=None):
        from sklearn.neighbors import NearestNeighbors
        self.y_ = np.asarray(y, dtype=float)
        self.w_ = np.ones(len(self.y_)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        self.nn_ = NearestNeighbors(n_neighbors=min(self.k, len(self.y_))).fit(X)
        return self

    def predict(self, X):
        _, idx = self.nn_.kneighbors(X)
        w = self.w_[idx]
        return (w * self.y_[idx]).sum(1) / w.sum(1)

    def predict_proba(self, X):
        p = self.predict(X)
        return np.column_stack([1 - p, p])


def _classifier():
    if PROBE == "knn":
        return make_pipeline(StandardScaler(), WeightedKNN())
    if PROBE == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return make_pipeline(HistGradientBoostingClassifier(**hgb_params()))
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))


def _fit_weighted(clf, z, y, w):
    """Fit a pipeline with sample weights on its last step (whatever the step is)."""
    return clf.fit(z, y, **{f"{clf.steps[-1][0]}__sample_weight": w})


def eligible_groups(obs: pd.DataFrame, datasets: list[str]) -> pd.DataFrame:
    """(dataset, cell type) pairs with enough young and old donors (usable age labels)."""
    o = obs[obs[BATCH_KEY].isin(datasets) & obs["age_label_ok"].astype(bool)
            & ~obs[LABEL_KEY].astype(str).isin(DROP_LABELS)]
    n = o.groupby([BATCH_KEY, LABEL_KEY, "donor_key", "age_group"], observed=True).size().reset_index(name="n")
    n = n[n.n >= MIN_CELLS_PER_DONOR]
    g = n.groupby([BATCH_KEY, LABEL_KEY, "age_group"], observed=True).donor_key.nunique().unstack(fill_value=0)
    g = g.reindex(columns=["young", "old"], fill_value=0)
    ok = g[(g.young >= MIN_DONORS_PER_GROUP) & (g.old >= MIN_DONORS_PER_GROUP)]
    return ok.reset_index().rename(columns={"young": "n_young_donors", "old": "n_old_donors"})


def _fit_predict(z, y, donors, train_mask, test_mask, seed) -> np.ndarray:
    clf = _fit_weighted(_classifier(), z[train_mask], y[train_mask],
                        _balanced_weights(donors[train_mask], y[train_mask]))
    return clf.predict_proba(z[test_mask])[:, 1]


def _pair_auc(z, y, donors, train_mask, young, old, seed) -> tuple[float, float]:
    te = np.isin(donors, [young, old])
    p = _fit_predict(z, y, donors, train_mask & ~te, te, seed)
    cell_auc = roc_auc_score(y[te], p, sample_weight=_donor_weights(donors[te]))
    d = donors[te]
    return cell_auc, float(p[d == old].mean() > p[d == young].mean())


def _group_auc(z, y, donors, split, scheme, seed) -> tuple[float, float]:
    """(cell-level AUC, donor-level AUC) for one (dataset, cell type), mean over held-out pairs."""
    if scheme == "all_donors":       # every young x old pair, trained on all other donors
        cand, train = np.ones(len(y), bool), np.ones(len(y), bool)
    elif scheme == "test_donors":    # the fixed test pair(s), trained on train donors only
        cand, train = split == "test", split == "train"
    else:
        raise ValueError(scheme)
    young = np.unique(donors[cand & (y == 0)])
    old = np.unique(donors[cand & (y == 1)])
    res = []
    for a in young:
        for b in old:
            tr = train & ~np.isin(donors, [a, b])
            if len(np.unique(y[tr])) == 2:
                res.append(_pair_auc(z, y, donors, tr, a, b, seed))
    if not res:
        return np.nan, np.nan
    return tuple(np.mean(res, axis=0))


def age_signal(obs: pd.DataFrame, z: np.ndarray, groups: pd.DataFrame, scheme: str = "all_donors",
               shuffle: bool = False, n_shuffles: int = 20, seed: int = config.SEED) -> pd.DataFrame:
    """Age AUC per (dataset, cell type). `obs` rows match `z` rows.
    shuffle=True: donor age groups are permuted inside each dataset (n_shuffles times; mean reported)."""
    rng = np.random.default_rng(seed)
    rows = []
    for ds, ds_groups in groups.groupby(BATCH_KEY):
        in_ds = (obs[BATCH_KEY].values == ds) & obs["age_label_ok"].astype(bool).values
        donor_age = obs.loc[in_ds].drop_duplicates("donor_key").set_index("donor_key")["age_group"].astype(str)
        perms = [donor_age] if not shuffle else [
            pd.Series(rng.permutation(donor_age.values), index=donor_age.index) for _ in range(n_shuffles)]
        for ct in ds_groups[LABEL_KEY]:
            m = in_ds & (obs[LABEL_KEY].astype(str).values == ct)
            donors = obs["donor_key"].values[m].astype(str)
            keep = pd.Series(donors).map(pd.Series(donors).value_counts()).values >= MIN_CELLS_PER_DONOR
            donors, zz = donors[keep], z[m][keep]
            split = obs["split"].values[m][keep].astype(str)
            res = []
            for p in perms:
                y = (p.reindex(donors).values == "old").astype(int)
                res.append(_group_auc(zz, y, donors, split, scheme, seed))
            cell_auc, donor_auc = np.nanmean(np.array(res, dtype=float), axis=0) if res else (np.nan, np.nan)
            rows.append({BATCH_KEY: ds, LABEL_KEY: ct, "n_cells": int(len(donors)),
                         "n_donors": int(len(np.unique(donors))), "cell_auc": cell_auc, "donor_auc": donor_auc})
    return pd.DataFrame(rows)


def exact_permutation(obs: pd.DataFrame, z: np.ndarray, groups: pd.DataFrame, dataset: str,
                      scheme: str = "all_donors", seed: int = config.SEED) -> pd.DataFrame:
    """Exact permutation test for one wide-age dataset: every way to label the same number of its donors 'old'
    (donor labels permuted jointly over the dataset's cell types, as in the shuffled control).
    One row per labelling: mean over cell types of cell_auc and donor_auc; `observed` marks the true labels."""
    import itertools
    g = groups[groups[BATCH_KEY] == dataset]
    in_ds = (obs[BATCH_KEY].values == dataset) & obs["age_label_ok"].astype(bool).values
    donor_age = obs.loc[in_ds].drop_duplicates("donor_key").set_index("donor_key")["age_group"].astype(str)
    donor_age = donor_age[donor_age.isin(["young", "old"])]
    true_old = frozenset(donor_age.index[donor_age == "old"])
    arrays = []
    for ct in g[LABEL_KEY]:
        m = in_ds & (obs[LABEL_KEY].astype(str).values == ct)
        donors = obs["donor_key"].values[m].astype(str)
        keep = pd.Series(donors).map(pd.Series(donors).value_counts()).values >= MIN_CELLS_PER_DONOR
        arrays.append((z[m][keep], donors[keep], obs["split"].values[m][keep].astype(str)))
    rows = []
    for old in itertools.combinations(sorted(donor_age.index), len(true_old)):
        res = []
        for zz, donors, split in arrays:
            y = np.isin(donors, old).astype(int)
            res.append(_group_auc(zz, y, donors, split, scheme, seed))
        cell_auc, donor_auc = np.nanmean(np.array(res, dtype=float), axis=0)
        rows.append({"cell_auc": cell_auc, "donor_auc": donor_auc, "observed": frozenset(old) == true_old})
    return pd.DataFrame(rows)


def _lodo_predicted_age(z, age, donors, alpha: float = 1.0) -> pd.Series:
    """Leave one donor out: ridge regression of age on the embedding, returns for each held-out donor its mean
    predicted age MINUS the training mean age (only the part that comes from the embedding).
    Why: the intercept alone (= mean age of the other donors) is exactly anti-correlated with the held-out age,
    which pushes a plain leave-one-out correlation towards -1 when there is no signal.
    Weights: each donor sums to 1 (as in the young / old metric), so alpha acts on the donor scale."""
    from sklearn.linear_model import Ridge
    w = _donor_weights(donors)
    out = {}
    for d in np.unique(donors):
        te = donors == d
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        model.fit(z[~te], age[~te], ridge__sample_weight=w[~te])
        out[d] = model.predict(z[te]).mean() - np.average(age[~te], weights=w[~te])
    return pd.Series(out)


def age_regression_permutation(obs: pd.DataFrame, z: np.ndarray, groups: pd.DataFrame, dataset: str,
                               n_perm: int = 1000, seed: int = config.SEED,
                               strata: pd.Series | None = None) -> pd.DataFrame:
    """Continuous-age version of the age signal, for one wide-age dataset. Uses every adult donor with an age
    (also 40-59 years, left out of the young / old metric). Per (dataset, cell type) group: Spearman correlation
    between leave-one-donor-out predicted age and true age, over donors; then mean over cell types.
    Row 0 = true ages; rows 1..n_perm = donor ages permuted inside the dataset (jointly over cell types).
    strata: optional donor_key -> group (e.g. sex); ages are then permuted only inside each group."""
    from scipy.stats import spearmanr
    rng = np.random.default_rng(seed)
    g = groups[groups[BATCH_KEY] == dataset]
    in_ds = (obs[BATCH_KEY].values == dataset) & (obs["age_used"].astype(float).values >= config.ADULT_MIN)
    donor_age = obs.loc[in_ds].drop_duplicates("donor_key").set_index("donor_key")["age_used"].astype(float)
    arrays = []
    for ct in g[LABEL_KEY]:
        m = in_ds & (obs[LABEL_KEY].astype(str).values == ct)
        donors = obs["donor_key"].values[m].astype(str)
        keep = pd.Series(donors).map(pd.Series(donors).value_counts()).values >= MIN_CELLS_PER_DONOR
        arrays.append((z[m][keep], donors[keep]))
    rows = []
    for i in range(n_perm + 1):
        if i == 0:
            ages = donor_age
        elif strata is None:
            ages = pd.Series(rng.permutation(donor_age.values), index=donor_age.index)
        else:
            v, s = donor_age.values.copy(), strata.reindex(donor_age.index).astype(str).values
            for level in np.unique(s):
                idx = np.where(s == level)[0]
                v[idx] = v[rng.permutation(idx)]
            ages = pd.Series(v, index=donor_age.index)
        rs, nd = [], []
        for zz, donors in arrays:
            pred = _lodo_predicted_age(zz, ages.reindex(donors).values, donors)
            rs.append(spearmanr(pred.values, ages.reindex(pred.index).values).statistic)
            nd.append(len(pred))
        rows.append({"perm": i, "spearman": float(np.nanmean(rs)), "n_donors_max": max(nd), "observed": i == 0})
    return pd.DataFrame(rows)


def pooled_permutation_p(nulls: dict[str, np.ndarray], observed: dict[str, float], n: int = 100_000,
                         seed: int = config.SEED) -> float:
    """p-value of the mean over datasets: datasets are independent, so the null of the mean is built by drawing one
    labelling per dataset at random. One-sided (age signal = AUC above the null)."""
    rng = np.random.default_rng(seed)
    draws = np.mean([rng.choice(v, n) for v in nulls.values()], axis=0)
    obs_mean = np.mean(list(observed.values()))
    return float(((draws >= obs_mean - 1e-12).sum() + 1) / (n + 1))


def reference_embeddings(adata, datasets: list[str], n_pcs: int = 50) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Positive control: PCA of each wide-age dataset alone (no integration needed).
    `adata` = raw counts on the 3,000 HVG. Returns {dataset: (embedding, cell names)}."""
    import scanpy as sc
    out = {}
    for ds in datasets:
        a = adata[adata.obs[BATCH_KEY].astype(str) == ds].copy()
        sc.pp.normalize_total(a, target_sum=1e4)
        sc.pp.log1p(a)
        sc.pp.pca(a, n_comps=min(n_pcs, a.n_obs - 1), random_state=config.SEED)
        out[ds] = (a.obsm["X_pca"], np.asarray(a.obs_names))
    return out


def summarize_age(df: pd.DataFrame, value: str = "cell_auc") -> pd.Series:
    """Mean over cell types inside each dataset, then mean over datasets (each dataset counts equally)."""
    per_ds = df.groupby(BATCH_KEY)[value].mean()
    return pd.Series({"mean": per_ds.mean(), **per_ds.to_dict()})


def calibrated_score(s_method: float, s_shuffled: float, s_reference: float) -> float:
    """0 = no more age signal than shuffled ages; 1 = as much as the unintegrated wide-age dataset alone."""
    return (s_method - s_shuffled) / (s_reference - s_shuffled)


# ------------------------------------------------------------- simulation (known age effect)
def sim_embedding_auc(obs: pd.DataFrame, z: np.ndarray, cell_type: str, label: str = "sim_age",
                      n_folds: int = 5, seed: int = config.SEED) -> float:
    """AUC of simulated old vs young from the embedding, in one cell type, all datasets pooled,
    cross-validated by **dataset** (StratifiedGroupKFold: a dataset is never in train and test). Holding out
    donors instead lets dataset features leak: the other donors of the held-out donor's dataset have mostly the
    opposite label, which pushes the AUC below 0.5. With whole datasets held out, a high AUC needs an age
    direction that transfers across datasets. The AUC is computed inside each fold (test folds need old and
    young donors) and averaged. Donors weighted equally."""
    from sklearn.model_selection import StratifiedGroupKFold
    m = (obs[LABEL_KEY].astype(str) == cell_type).values
    donors = obs["donor_key"].astype(str).values[m]
    counts = pd.Series(donors).value_counts()
    keep = pd.Series(donors).map(counts).values >= MIN_CELLS_PER_DONOR
    donors, zz = donors[keep], z[m][keep]
    y = (obs[label].astype(str).values[m][keep] == "old").astype(int)
    aucs = []
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    datasets = obs[BATCH_KEY].astype(str).values[m][keep]
    for tr, te in cv.split(zz, y, datasets):
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        clf = _classifier()
        clf.fit(zz[tr], y[tr], logisticregression__sample_weight=_balanced_weights(donors[tr], y[tr]))
        aucs.append(roc_auc_score(y[te], clf.predict_proba(zz[te])[:, 1], sample_weight=_donor_weights(donors[te])))
    return float(np.mean(aucs)) if aucs else np.nan


def sim_gene_recovery(pb: pd.DataFrame, donor_age: pd.Series, donor_dataset: pd.Series, true_lfc: np.ndarray,
                      covariate: bool = False) -> dict:
    """Gene-level recovery of the simulated effect from donor pseudobulk (donors x genes, mean log expression).
    covariate=False: old vs young difference (Welch t). covariate=True: per-gene linear model
    expr ~ dataset + old (t of the 'old' coefficient); not estimable when age = dataset.
    Returns: Spearman correlation of the estimated effect with the true LFC (all genes); Pearson correlation
    on the affected genes only (size and direction); AUROC of |t| for affected vs unaffected genes."""
    from scipy import stats
    old = (donor_age.reindex(pb.index).astype(str) == "old").values
    Y = pb.values
    if not covariate:
        t, _ = stats.ttest_ind(Y[old], Y[~old], axis=0, equal_var=False)
        est = Y[old].mean(0) - Y[~old].mean(0)
    else:
        D = pd.get_dummies(donor_dataset.reindex(pb.index).astype(str), drop_first=True).values.astype(float)
        Xd = np.column_stack([np.ones(len(old)), old.astype(float), D])
        if np.linalg.matrix_rank(Xd) < Xd.shape[1]:
            return {"spearman": np.nan, "corr_affected": np.nan, "auroc": np.nan}
        beta, _, _, _ = np.linalg.lstsq(Xd, Y, rcond=None)
        dof = len(old) - Xd.shape[1]
        if dof < 1:
            return {"spearman": np.nan, "corr_affected": np.nan, "auroc": np.nan}
        resid = Y - Xd @ beta
        s2 = (resid ** 2).sum(0) / dof
        var_b = np.linalg.inv(Xd.T @ Xd)[1, 1]
        est = beta[1]
        t = est / np.sqrt(s2 * var_b + 1e-12)
    t = np.nan_to_num(t)
    affected = true_lfc != 0
    return {"spearman": stats.spearmanr(est, true_lfc).statistic,
            "corr_affected": stats.pearsonr(est[affected], true_lfc[affected]).statistic,
            "auroc": roc_auc_score(affected, np.abs(t))}
