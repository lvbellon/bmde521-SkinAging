"""Simulated source/target with a shared age signal and a platform shift."""
import numpy as np
import pandas as pd

from transferclock import SourceClock, person_test


def _sim(n, genes, age, shift, rng, signal=True):
    base = rng.gamma(2, 50, size=len(genes))
    eff = np.zeros(len(genes)); eff[:40] = rng.normal(0, 0.02, 40) if signal else 0
    lam = base[None] * np.exp(eff[None] * (age[:, None] - 50)) * np.exp(shift)[None]
    return pd.DataFrame(rng.poisson(lam * 20), columns=genes)


def test_transfer_recovers_age_and_is_calibrated():
    rng = np.random.default_rng(0)
    genes = [f"g{i}" for i in range(300)]
    sa = rng.uniform(20, 80, 400)
    src = _sim(400, genes, sa, np.zeros(300), rng)
    shift = rng.normal(0, 1, 300)                                   # platform effect per gene
    ta = np.r_[rng.uniform(20, 39, 40), rng.uniform(60, 80, 15)]
    tgt = _sim(55, genes, ta, shift, rng)
    clock = SourceClock(top_genes=0).fit(src, sa, genes)
    sc = clock.transfer(tgt, standardise="z")
    r = person_test(sc, ta, np.array(["f"] * 55), n_perm=200, n_boot=200)
    assert r.iloc[0].auc > 0.8 and r.iloc[0].p < 0.05
    null = clock.transfer(_sim(55, genes, ta, shift, rng, signal=False), standardise="z")
    r0 = person_test(null, ta, np.array(["f"] * 55), n_perm=200, n_boot=200)
    assert r0.iloc[0].auc < 0.8
