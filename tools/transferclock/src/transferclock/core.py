"""transferclock core: source clock on bulk, pseudobulk transfer to a single-cell cohort, person-level test.

Design: docs/p2_transfer_clock_design.md. Nothing here is ever fitted on the target cohort's ages.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.linear_model import ElasticNetCV, RidgeCV
from sklearn.model_selection import KFold

# ------------------------------------------------------------------ expression helpers


def log_cpm(counts: pd.DataFrame) -> pd.DataFrame:
    """samples x genes counts -> log1p(CPM)."""
    lib = counts.sum(1).replace(0, 1)
    return np.log1p(counts.div(lib, axis=0) * 1e6)


def pseudobulk(X, person, genes) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sum a cells x genes count matrix per person.

    Returns (counts: person x gene, covariates: n_cells, med_umi per person)."""
    X = sp.csr_matrix(X)
    person = np.asarray(person).astype(str)
    cats, inv = np.unique(person, return_inverse=True)
    G = sp.csr_matrix((np.ones(len(person)), (inv, np.arange(len(person)))), shape=(len(cats), len(person)))
    pb = pd.DataFrame(np.asarray((G @ X).todense()), index=cats, columns=pd.Index(genes).astype(str))
    pb = pb.T.groupby(level=0).sum().T                              # sum duplicated gene symbols
    umi = np.asarray(X.sum(1)).ravel()
    cov = pd.DataFrame({"person": person, "umi": umi}).groupby("person").agg(
        n_cells=("umi", "size"), med_umi=("umi", "median"))
    return pb, cov.loc[cats]


def detected(X, genes, threshold: float) -> pd.Index:
    """Genes detected (count > 0) in at least `threshold` of cells."""
    X = sp.csr_matrix(X)
    frac = np.asarray((X > 0).mean(0)).ravel()
    g = pd.Series(frac, index=pd.Index(genes).astype(str))
    g = g.groupby(level=0).max()
    return g.index[g >= threshold]


# ------------------------------------------------------------------ source clock


class SourceClock:
    """Age model fitted on source bulk (log CPM, genes standardised within the source)."""

    def __init__(self, model: str = "enet", top_genes: int = 5000, seed: int = 0):
        self.model, self.top_genes, self.seed = model, top_genes, seed

    def fit(self, source_counts: pd.DataFrame, ages, genes) -> "SourceClock":
        """source_counts: samples x genes (symbols). genes: candidate genes (e.g. detected in target)."""
        cpm = source_counts.div(source_counts.sum(1).replace(0, 1), axis=0) * 1e6
        keep = [g for g in pd.Index(genes) if g in cpm.columns]
        keep = [g for g in keep if cpm[g].mean() >= 1]
        L = np.log1p(cpm[keep])
        if self.top_genes and len(keep) > self.top_genes:
            keep = list(L.var().sort_values(ascending=False).index[: self.top_genes])
            L = L[keep]
        self.genes = keep
        self.src_mean, self.src_sd = L.mean(), L.std().replace(0, 1)
        Z = ((L - self.src_mean) / self.src_sd).values
        y = np.asarray(ages, dtype=float)
        if self.model == "enet":
            m = ElasticNetCV(l1_ratio=0.5, cv=KFold(5, shuffle=True, random_state=self.seed), alphas=50,
                             max_iter=5000, n_jobs=-1, random_state=self.seed)
        else:
            m = RidgeCV(alphas=np.logspace(-1, 5, 30))
        self.m = m.fit(Z, y)
        self.source_logcpm = L
        return self

    def cv_spearman(self, source_counts, ages, k: int = 5) -> float:
        """Cross-validated Spearman inside the source (sanity check of the clock)."""
        y = np.asarray(ages, dtype=float)
        pred = np.zeros(len(y))
        for tr, te in KFold(k, shuffle=True, random_state=self.seed).split(y):
            c = SourceClock(self.model, self.top_genes, self.seed).fit(source_counts.iloc[tr], y[tr], self.genes)
            pred[te] = c.transfer(source_counts.iloc[te], standardise="source")
        return float(spearmanr(pred, y)[0])

    def transfer(self, target_counts: pd.DataFrame, standardise: str = "z") -> np.ndarray:
        """Score target people (pseudobulk counts, person x gene).

        standardise: "z" = each gene z-scored within the target cohort (default);
                     "none" = target log CPM scaled with the SOURCE mean / sd (no platform fix);
                     "quantile" = each gene's target values mapped to the source quantiles of that gene;
                     "source" = internal (cross-validation inside the source)."""
        T = log_cpm(target_counts.reindex(columns=self.genes, fill_value=0))
        if standardise == "z":
            Z = (T - T.mean()) / T.std().replace(0, 1)
        elif standardise in ("none", "source"):
            Z = (T - self.src_mean) / self.src_sd
        elif standardise == "quantile":
            S = self.source_logcpm
            Q = T.rank(pct=True)
            mapped = {g: np.quantile(S[g].values, np.clip(Q[g].values, 0, 1)) for g in self.genes}
            Z = (pd.DataFrame(mapped, index=T.index)[self.genes] - self.src_mean) / self.src_sd
        else:
            raise ValueError(standardise)
        return self.m.predict(Z.values)


# ------------------------------------------------------------------ person-level calibrated test


def _auc(score, is_old):
    o, y = score[is_old], score[~is_old]
    return mannwhitneyu(o, y).statistic / (len(o) * len(y))


def residualise(score, covariates: pd.DataFrame) -> np.ndarray:
    C = np.column_stack([np.ones(len(score)), covariates.values])
    beta, *_ = np.linalg.lstsq(C, score, rcond=None)
    return score - C @ beta


def person_test(score, age, sex, young_max=40, old_min=60, n_perm=1000, n_boot=2000, seed=0) -> pd.DataFrame:
    """Within each sex: AUC old (>= old_min) vs young (< young_max), one-sided permutation p (labels permuted among
    that sex's young and old), person-bootstrap CI; plus Spearman with age over all people (ages permuted within sex)."""
    rng = np.random.default_rng(seed)
    score, age, sex = np.asarray(score, float), np.asarray(age, float), np.asarray(sex).astype(str)
    rows = []
    for s in np.unique(sex):
        m = (sex == s) & ((age < young_max) | (age >= old_min))
        if m.sum() < 4:
            continue
        sc_, old = score[m], age[m] >= old_min
        if old.sum() < 2 or (~old).sum() < 2:
            continue
        a = _auc(sc_, old)
        null = np.array([_auc(sc_, rng.permutation(old)) for _ in range(n_perm)])
        yi, oi = np.where(~old)[0], np.where(old)[0]
        bs = [_auc(sc_[np.r_[rng.choice(yi, len(yi)), rng.choice(oi, len(oi))]],
                   np.r_[np.zeros(len(yi), bool), np.ones(len(oi), bool)]) for _ in range(n_boot)]
        rows.append(dict(sex=s, n_young=int((~old).sum()), n_old=int(old.sum()), auc=a,
                         ci_low=np.quantile(bs, .025), ci_high=np.quantile(bs, .975),
                         p=((null >= a - 1e-12).sum() + 1) / (n_perm + 1)))
    rho = spearmanr(score, age)[0]
    nr = []
    for _ in range(min(n_perm, 1000)):
        pa = age.copy()
        for s in np.unique(sex):
            i = np.where(sex == s)[0]
            pa[i] = rng.permutation(pa[i])
        nr.append(spearmanr(score, pa)[0])
    rows.append(dict(sex="all (Spearman)", auc=rho, p=((np.array(nr) >= rho - 1e-12).sum() + 1) / (len(nr) + 1)))
    return pd.DataFrame(rows)
