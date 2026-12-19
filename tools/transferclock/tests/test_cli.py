"""End-to-end CLI test on simulated data, plus pseudobulk and calibration checks."""
import numpy as np
import pandas as pd
import anndata as ad
import scipy.sparse as sp

from transferclock import SourceClock, person_test, pseudobulk
from transferclock.cli import main


def _effects(rng, genes):
    eff = np.zeros(len(genes)); eff[:40] = rng.normal(0, 0.06, 40)
    return eff


def _cells(rng, genes, ages, shift, eff, per_person=30):
    base = rng.gamma(2, 0.5, len(genes))
    X, obs = [], []
    for i, a in enumerate(ages):
        lam = base * np.exp(eff * (a - 50)) * np.exp(shift)
        X.append(rng.poisson(lam, size=(per_person, len(genes))))
        obs += [dict(donor=f"p{i}", age=a, sex="F" if i % 2 else "M")] * per_person
    return ad.AnnData(sp.csr_matrix(np.vstack(X).astype(np.float32)), obs=pd.DataFrame(obs).astype({"donor": str}),
                      var=pd.DataFrame(index=genes))


def _source(rng, genes, eff, n=300):
    ages = rng.uniform(20, 80, n)
    base = rng.gamma(2, 50, len(genes))
    lam = base[None] * np.exp(eff[None] * (ages[:, None] - 50))
    return pd.DataFrame(rng.poisson(lam * 20), columns=genes, index=[f"s{i}" for i in range(n)]), ages


def test_cli_end_to_end(tmp_path):
    rng = np.random.default_rng(1)
    genes = [f"g{i}" for i in range(200)]
    eff = _effects(rng, genes)
    src, sa = _source(rng, genes, eff)
    src.to_csv(tmp_path / "src.csv")
    pd.Series(sa, index=src.index, name="age").to_csv(tmp_path / "ages.csv")
    ages = np.r_[rng.uniform(20, 39, 30), rng.uniform(60, 80, 12)]
    _cells(rng, genes, ages, rng.normal(0, 1, 200), eff).write_h5ad(tmp_path / "t.h5ad")
    main(["run", "--target", str(tmp_path / "t.h5ad"), "--person-col", "donor", "--age-col", "age",
          "--sex-col", "sex", "--source-counts", str(tmp_path / "src.csv"), "--source-ages", str(tmp_path / "ages.csv"),
          "--top-genes", "0", "--n-perm", "200", "--n-boot", "200", "--threshold", "0.01",
          "--save-clock", str(tmp_path / "clock.pkl"), "--out", str(tmp_path / "out")])
    s = pd.read_csv(tmp_path / "out" / "scores.csv")
    assert len(s) == 42 and {"score", "score_adjusted", "n_cells", "age", "sex"} <= set(s.columns)
    t = pd.read_csv(tmp_path / "out" / "test.csv")
    assert t.set_index("sex").loc["all (Spearman)", "auc"] > 0.4 and (t.p < 0.05).all()
    # label-free scoring with a saved clock
    main(["run", "--target", str(tmp_path / "t.h5ad"), "--person-col", "donor", "--load-clock",
          str(tmp_path / "clock.pkl"), "--out", str(tmp_path / "out2")])
    s2 = pd.read_csv(tmp_path / "out2" / "scores.csv")
    assert np.allclose(s2.score.values, s.score.values)
    assert not (tmp_path / "out2" / "test.csv").exists()


def test_pseudobulk_sums_duplicate_symbols():
    X = sp.csr_matrix(np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]))
    pb, cov = pseudobulk(X, ["a", "a", "b"], ["G1", "G1", "G2"])
    assert list(pb.columns) == ["G1", "G2"]
    assert pb.loc["a", "G1"] == 1 + 2 + 4 + 5 and pb.loc["b", "G2"] == 9
    assert cov.loc["a", "n_cells"] == 2


def test_quantile_transfer_calibrated_without_signal():
    rng = np.random.default_rng(3)
    genes = [f"g{i}" for i in range(200)]
    src, sa = _source(rng, genes, _effects(rng, genes))
    clock = SourceClock(model="ridge", top_genes=0).fit(src, sa, genes)
    hits = 0
    for _ in range(20):
        ages = np.r_[rng.uniform(20, 39, 17), rng.uniform(60, 80, 7)]
        tgt = pd.DataFrame(rng.poisson(rng.gamma(2, 50, 200)[None] * 20, (24, 200)), columns=genes)
        r = person_test(clock.transfer(tgt, standardise="quantile"), ages, np.array(["f"] * 24), n_perm=200, n_boot=50)
        hits += r.iloc[0].p < 0.05
    assert hits <= 4          # nominal 5 % of 20 = 1; allow sampling noise
