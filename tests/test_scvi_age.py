"""Checks for the scVI-Age label rules and the age module (run: python -m pytest tests)."""
import numpy as np
import pandas as pd
import torch

from src import config, scvi_age
from src.age_module import AgeModule


def _obs():
    rows = []
    for ds, split, grp, ok in [("A", "train", "young", True), ("A", "train", "old", True), ("A", "test", "old", True),
                               ("A", "train", "middle", False), ("Gur_2022_external", "external", "old", True),
                               (config.AGE_LABEL_EXCLUDED_DATASETS[0], "train", "old", True)]:
        for d in range(2):
            for _ in range(3):
                rows.append(dict(dataset=ds, split=split, age_group=grp, age_label_ok=ok,
                                 donor_key=f"{ds}|{split}|{grp}|{d}"))
    return pd.DataFrame(rows)


def test_age_labels_only_train_donors_with_usable_label():
    obs = _obs()
    target, mask, _ = scvi_age.age_labels(obs)
    used = obs[mask > 0]
    assert set(used.split) == {"train"} and set(used.age_group) == {"young", "old"}
    assert "Gur_2022_external" not in set(used.dataset)
    assert config.AGE_LABEL_EXCLUDED_DATASETS[0] not in set(used.dataset)
    assert np.allclose(target[mask > 0], (used.age_group == "old").astype(float))
    assert (target[mask == 0] == 0).all()


def test_shuffled_labels_keep_cells_and_balance():
    obs = _obs()
    t0, m0, _ = scvi_age.age_labels(obs)
    t1, m1, _ = scvi_age.age_labels(obs, shuffle=True, seed=3)
    assert (m0 == m1).all() and t0[m0 > 0].sum() == t1[m1 > 0].sum()


def test_dataset_offset_absorbs_single_age_dataset():
    """A dataset with only old donors: the offset alone can fit it, so the encoder gets ~no gradient from it."""
    torch.manual_seed(0)
    mod = AgeModule(latent_dim=4, n_offset_datasets=2)
    z = torch.randn(64, 4, requires_grad=True)
    ds = torch.zeros(64, dtype=torch.long)            # all cells from dataset 0, all old
    target, mask = torch.ones(64), torch.ones(64)
    with torch.no_grad():
        mod.dataset_offset.weight[0] = 20.0             # offset already explains "dataset 0 = old"
    loss = mod.age_loss(z, target, mask, ds)
    loss.backward()
    assert loss.item() < 1e-3 and z.grad.abs().max().item() < 1e-3


def test_regression_labels_balanced():
    obs = _obs()
    obs["age_used"] = obs.age_group.map({"young": 25.0, "old": 70.0, "middle": 50.0})
    obs.loc[obs.donor_key.str.contains("young|0"), "age_used"] += 1      # some spread
    t, m, w = scvi_age.age_labels(obs, mode="regression", balanced=True)
    used = obs[m > 0]
    assert set(used.split) == {"train"} and "middle" in set(used.age_group)   # 40-59 now used
    assert "Gur_2022_external" not in set(used.dataset)
    assert abs(w[m > 0].mean() - 1) < 1e-6
    per_donor = pd.Series(w[m > 0]).groupby(used.donor_key.values).sum()
    assert np.allclose(per_donor, per_donor.iloc[0])                            # each donor counts equally
