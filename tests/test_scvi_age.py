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


def _people_batch(n_people=40, cells=6, seed=0):
    import torch
    g = torch.Generator().manual_seed(seed)
    person = torch.arange(n_people).repeat_interleave(cells)
    age = torch.randn(n_people, generator=g)
    age = age - age.mean()
    return g, person, age


def test_crossfit_loss_rewards_shared_age_not_person_identity():
    """v3: an age direction shared across people gives a low cross-fitted loss; a per-person code that fits the
    (shuffled) ages perfectly in-sample does not transfer to the other half of the people and stays near var(y)."""
    import torch
    from src.age_module import AgeModule
    g, person, age = _people_batch()
    n = len(person)
    y = age[person]
    mask, ds, w = torch.ones(n), torch.zeros(n, dtype=torch.long), torch.ones(n)
    m = AgeModule(10, mode="regression", head="crossfit", ridge_alpha=0.1)
    # shared direction: dim 0 = age + noise
    z_age = torch.randn(n, 10, generator=g) * 0.3
    z_age[:, 0] += y
    # person identity: 10 random dims per person + a dim that equals each person's (random) value
    code = torch.randn(40, 10, generator=g)
    z_id = code[person] + 0.05 * torch.randn(n, 10, generator=g)
    torch.manual_seed(0)
    l_age = float(m.age_loss(z_age, y, mask, ds, w, person))
    l_id = float(m.age_loss(z_id, y, mask, ds, w, person))
    assert l_age < 0.3 * float(y.var())
    assert l_id > 0.7 * float(y.var())


def test_crossfit_loss_ignores_between_dataset_shift_and_backprops():
    import torch
    from src.age_module import AgeModule
    g, person, age = _people_batch()
    n = len(person)
    ds = (person >= 20).long()
    y = age[person]
    z = torch.randn(n, 10, generator=g) * 0.3
    z[:, 0] += y
    z[ds == 1] += 5.0                                    # dataset shift in z must not matter
    z.requires_grad_(True)
    m = AgeModule(10, mode="regression", head="crossfit")
    loss = m.age_loss(z, y, torch.ones(n), ds, torch.ones(n), person)
    loss.backward()
    assert float(loss) < 0.3 * float(y.var()) and z.grad is not None and torch.isfinite(z.grad).all()


def test_center_dataset_targets():
    import pandas as pd
    from src import scvi_age
    obs = pd.DataFrame({"split": "train", "dataset": ["a"] * 4 + ["b"] * 4,
                        "donor_key": ["a1", "a1", "a2", "a2", "b1", "b1", "b2", "b2"],
                        "age_used": [30, 30, 70, 70, 50, 50, 60, 60]})
    t, m, _ = scvi_age.age_labels(obs, mode="regression", center_dataset=True)
    assert m.all() and abs(t[:4].mean()) < 1e-6 and abs(t[4:].mean()) < 1e-6 and t[2] > t[0]


def test_crossfit_pooled_person_variant():
    import torch
    from src.age_module import AgeModule
    g, person, age = _people_batch()
    n = len(person)
    y = age[person]
    z = torch.randn(n, 10, generator=g) * 0.3
    z[:, 0] += y
    code = torch.randn(40, 10, generator=g)
    z_id = code[person] + 0.05 * torch.randn(n, 10, generator=g)
    m = AgeModule(10, mode="regression", head="crossfit", pool_person=True)
    args = (torch.ones(n), torch.zeros(n, dtype=torch.long), torch.ones(n), person)
    assert float(m.age_loss(z, y, *args)) < 0.3 * float(y.var())
    assert float(m.age_loss(z_id, y, *args)) > 0.7 * float(y.var())
