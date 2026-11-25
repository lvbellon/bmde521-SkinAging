"""Fast checks for the data-independent code (run: python -m pytest tests)."""
import numpy as np
import pandas as pd
import torch

from src.age_module import AgeModule, grad_reverse
from src.splits import age_group, make_donor_splits, wide_age_datasets
from src.audit import parse_age, parse_age_range


def test_grl_reverses_gradient():
    x = torch.ones(3, requires_grad=True)
    grad_reverse(x, 0.5).sum().backward()
    assert torch.allclose(x.grad, torch.full((3,), -0.5))


def test_age_module_masks_and_trains():
    torch.manual_seed(0)
    n, d = 256, 8
    z = torch.randn(n, d)
    y = (z[:, 0] > 0).float()                      # age group is encoded in z[:, 0]
    mask = torch.ones(n); mask[: n // 2] = 0       # half the cells have no age label
    ds = torch.randint(0, 3, (n,))
    m = AgeModule(d, n_datasets=3)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    for _ in range(200):
        out = m(z, y, mask, ds, lambda_age=1.0, lambda_adv=0.1)
        opt.zero_grad(); out["total"].backward(); opt.step()
    acc = ((m.predict_age(z) > 0).float() == y).float().mean()
    assert acc > 0.9
    # no labelled cells -> zero loss, still differentiable
    zero = m.age_loss(z.requires_grad_(), y, torch.zeros(n))
    zero.backward()
    assert zero.item() == 0.0


def test_age_parsing_and_groups():
    assert parse_age("34") == 34 and np.isnan(parse_age("unknown"))
    assert parse_age_range("40-49") == (40.0, 49.0)
    assert [age_group(a) for a in (0, 25, 45, 70, np.nan)] == ["pediatric", "young", "middle", "old", "unknown"]


def test_splits_are_by_donor_and_stratified():
    donors = pd.DataFrame({
        "donor_key": [f"A|{i}" for i in range(10)] + [f"B|{i}" for i in range(3)],
        "dataset": ["A"] * 10 + ["B"] * 3,
        "age_group": ["young"] * 5 + ["old"] * 5 + ["young", "unknown", "young"],
    })
    s = make_donor_splits(donors)
    assert s["donor_key"].is_unique
    a = s[s.dataset == "A"]
    for g in ("young", "old"):
        assert (a[a.age_group == g]["split"] == "test").sum() == 1
    assert s.loc[s.age_group == "unknown", "split"].eq("train").all()
    assert not (s["split"] == "val").any()          # no fixed validation split
    assert s.loc[s.age_group == "unknown", "age_label_ok"].eq(False).all()
    assert wide_age_datasets(donors) == ["A"]


def test_age_coverage_levels_and_exclusion():
    from src import config
    from src.splits import age_coverage
    ex = config.AGE_LABEL_EXCLUDED_DATASETS[0]
    donors = pd.DataFrame({
        "dataset": ["W"] * 4 + ["S"] * 2 + [ex] * 4,
        "age_group": ["young", "young", "old", "old", "young", "old"] + ["young", "young", "old", "old"],
    })
    donors["donor_key"] = donors["dataset"] + "|" + donors.index.astype(str)
    cov = age_coverage(donors)
    assert cov["W"] == "wide" and cov["S"] == "some" and cov[ex] == "none"


def test_read_csr_rows_matches_anndata(tmp_path):
    import anndata as ad
    import scipy.sparse as sp
    from src.io_utils import read_csr_rows
    rng = np.random.default_rng(0)
    X = sp.random(300, 50, density=0.2, format="csr", random_state=0, dtype=np.float32)
    a = ad.AnnData(X)
    a.layers["raw_counts"] = X.copy()
    f = tmp_path / "x.h5ad"
    a.write_h5ad(f)
    rows = np.sort(rng.choice(300, 40, replace=False))
    cols = np.array([3, 0, 49, 10])
    got = read_csr_rows(f, "layers/raw_counts", rows, cols, chunk_rows=7)
    assert abs(got - X[rows][:, cols]).sum() == 0
