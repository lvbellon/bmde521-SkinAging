"""Person-structure distillation (v4, 2026-12-08): keep, inside the integrated latent, the differences between people that
each dataset shows on its own. Uses NO age labels.

Idea from relational knowledge distillation (Park et al. 2019): a student keeps the teacher's relations between samples.
Here the teacher is each dataset x cell type analysed alone, and the relations are those between PEOPLE:

| Step | How |
|---|---|
| Teacher | in each dataset x cell-type group with >= MIN_PEOPLE people of >= MIN_CELLS cells: person pseudobulk (mean of log-normalised counts), centred; PCA; the person's scores on the top K components, scaled so the group's total person-level variance = 1 |
| Target | every cell of a valid (group, person) gets its person's K scores (padded with 0 when the group has < K + 1 people) |
| Student | per-group linear map W_g z + b_g (learned) predicts the target; weighted MSE, each person weighted equally |

Why it can help age: age is a person-level variable; Gur alone keeps it (donor AUC 0.81), integration loses some. The
loss asks the shared encoder to keep between-person differences in general, without telling it which ones are age.
include_gur=False (default) keeps the external evaluation data out of the teacher, so any gain on Gur is transfer.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from torch import nn

K, MIN_PEOPLE, MIN_CELLS = 10, 3, 10
GUR = "Gur_2022_external"


def teacher_targets(adata, k: int = K, include_gur: bool = False, min_people: int = MIN_PEOPLE,
                    min_cells: int = MIN_CELLS) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """(target n x k, mask n, weight n, group n, summary) from raw counts in adata.X and obs dataset / cell_type /
    donor_key. group = -1 for cells outside any valid group."""
    obs = adata.obs
    X = sp.csr_matrix(adata.X, dtype=np.float32)
    lib = np.asarray(X.sum(1)).ravel()
    X = sp.diags(1e4 / np.maximum(lib, 1)) @ X
    X.data = np.log1p(X.data)
    X = sp.csr_matrix(X)
    n = adata.n_obs
    target = np.zeros((n, k), np.float32)
    group = np.full(n, -1, np.int64)
    rows = []
    keys = obs["dataset"].astype(str) + "|" + obs["cell_type"].astype(str)
    person = obs["donor_key"].astype(str).values
    g_id = 0
    for key, idx in pd.Series(np.arange(n)).groupby(keys.values).groups.items():
        idx = np.asarray(idx)
        if not include_gur and key.startswith(GUR + "|"):
            continue
        vc = pd.Series(person[idx]).value_counts()
        ok_p = vc.index[vc >= min_cells]
        if len(ok_p) < min_people:
            continue
        idx = idx[np.isin(person[idx], ok_p)]
        codes, uniq = pd.factorize(person[idx])
        M = sp.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))))
        pb = np.asarray((M @ X[idx]).todense()) / np.bincount(codes)[:, None]
        pb = pb - pb.mean(0)
        u, s, _ = np.linalg.svd(pb, full_matrices=False)
        kk = min(k, len(uniq) - 1)
        scores = u[:, :kk] * s[:kk]
        scores = scores / np.sqrt((scores ** 2).sum() / len(uniq) + 1e-12)   # total person variance = 1
        target[idx, :kk] = scores[codes]
        group[idx] = g_id
        rows.append({"group": key, "group_id": g_id, "people": len(uniq), "cells": len(idx), "k": kk})
        g_id += 1
    mask = (group >= 0).astype(np.float32)
    cnt = pd.Series(person[mask > 0]).value_counts()
    weight = np.where(mask > 0, 1.0 / pd.Series(person).map(cnt).fillna(1).values, 0.0)
    if mask.sum():
        weight = weight / weight[mask > 0].mean()
    return target, mask, weight.astype(np.float32), group, pd.DataFrame(rows)


class DistillHead(nn.Module):
    """Per-group linear map z -> teacher person scores; loss = person-balanced MSE over cells with mask 1."""

    def __init__(self, latent_dim: int, n_groups: int, k: int = K):
        super().__init__()
        self.W = nn.Parameter(torch.zeros(max(n_groups, 1), latent_dim, k))
        self.b = nn.Parameter(torch.zeros(max(n_groups, 1), k))
        nn.init.normal_(self.W, std=0.1)

    def forward(self, z, target, mask, weight, group):
        m = mask.view(-1) > 0
        if m.sum() == 0:
            return z.sum() * 0.0
        g = group.view(-1)[m].long()
        pred = torch.einsum("nd,ndk->nk", z[m], self.W[g]) + self.b[g]
        w = weight.view(-1)[m]
        per_cell = ((pred - target[m]) ** 2).sum(1)
        return (w * per_cell).sum() / w.sum().clamp_min(1e-8)
