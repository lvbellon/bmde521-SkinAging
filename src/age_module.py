"""The shared age module (code_agent_handoff.md, section 6b).

Plugged on the latent space z of a base model (scVI or scCobra):

    z ──► age head (small MLP)          → age loss       (keep age signal)
    z ──► GRL ─► dataset classifier     → adversary loss (remove dataset effect; optional)

The base model adds  lambda_age * age_loss + lambda_adv * adv_loss  to its own loss.
The module is identical for both base models, so the comparison is fair.

Circularity rules (section 6c) are enforced by the caller through `age_mask`:
only cells of TRAIN donors with a young/old label (or a known age, in regression
mode) have mask = 1. Shuffled-age ablation = shuffle donor ages before building
`age_target`; the module itself is unchanged.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.alpha * grad, None


def grad_reverse(x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    """Gradient reversal layer (GRL): identity forward, -alpha * gradient backward."""
    return _GradReverse.apply(x, alpha)


def _mlp(d_in: int, d_hidden: int, d_out: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(d_in, d_hidden), nn.LayerNorm(d_hidden), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(d_hidden, d_out),
    )


class AgeModule(nn.Module):
    """Age head (+ optional dataset adversary) on a latent space.

    Parameters
    ----------
    latent_dim : size of z.
    mode : "classification" (young vs old, binary) or "regression" (age in years,
        standardised by the caller).
    n_datasets : number of datasets for the adversary; None disables it
        (e.g. scCobra already has its own domain adaptation).
    head : "mlp" (64 hidden units, v1), "linear" (v2: one weight per latent dimension) or "crossfit" (v3: no learned
        head; in every mini-batch a ridge head is fitted in closed form on half of the labelled PEOPLE and scored on
        the other half, both ways. A per-person value that does not transfer to other people (person identity,
        shuffled ages) cannot lower this loss; only an age direction shared across people can).
    head_l2 : L2 penalty on the head weights, added to the age loss (v2 regularisation).
    ridge_alpha : ridge penalty of the v3 closed-form head (on weighted, dataset-centred z).
    """

    def __init__(self, latent_dim: int, mode: str = "classification",
                 n_datasets: int | None = None, hidden: int = 64, dropout: float = 0.1,
                 grl_alpha: float = 1.0, n_offset_datasets: int | None = None, head: str = "mlp",
                 head_l2: float = 0.0, ridge_alpha: float = 0.1, pool_person: bool = False):
        super().__init__()
        if mode not in ("classification", "regression"):
            raise ValueError(f"unknown mode {mode!r}")
        self.mode = mode
        self.grl_alpha = grl_alpha
        if head not in ("mlp", "linear", "crossfit"):
            raise ValueError(f"unknown head {head!r}")
        if head == "crossfit" and mode != "regression":
            raise ValueError("the crossfit head needs mode='regression'")
        self.head = head
        self.ridge_alpha = float(ridge_alpha)
        self.pool_person = bool(pool_person)   # v3b: fit / score on person means of z (one row per person)
        self.age_head = (_mlp(latent_dim, hidden, 1, dropout) if head == "mlp" else
                         nn.Linear(latent_dim, 1) if head == "linear" else None)
        self.head_l2 = float(head_l2)
        self.dataset_head = _mlp(latent_dim, hidden, n_datasets, dropout) if n_datasets else None
        # Within-dataset age: one learned offset per dataset absorbs "this dataset is mostly old/young",
        # so the head (and the encoder) only gain from age differences INSIDE a dataset. A dataset with a
        # single age group is then explained by its offset alone and does not push z towards dataset identity.
        # (v3 instead centres z and the target within each dataset, see crossfit_loss)
        self.dataset_offset = nn.Embedding(n_offset_datasets, 1) if (n_offset_datasets and head != "crossfit") else None
        if self.dataset_offset is not None:
            nn.init.zeros_(self.dataset_offset.weight)

    def predict_age(self, z: torch.Tensor, dataset_idx: torch.Tensor | None = None) -> torch.Tensor:
        """Logit (classification) or standardised age (regression), shape (n,)."""
        if self.age_head is None:
            raise ValueError("the crossfit head has no fixed weights; it only defines a training loss")
        out = self.age_head(z).squeeze(-1)
        if self.dataset_offset is not None and dataset_idx is not None:
            out = out + self.dataset_offset(dataset_idx.view(-1).long()).squeeze(-1)
        return out

    def crossfit_loss(self, z: torch.Tensor, age_target: torch.Tensor, age_mask: torch.Tensor,
                      dataset_idx: torch.Tensor, person: torch.Tensor,
                      age_weight: torch.Tensor | None = None) -> torch.Tensor:
        """v3: person-level cross-fitted ridge loss (see class docstring).

        z is centred within each dataset over ALL cells of that dataset in the batch; the target is expected to be
        centred within dataset already (scvi_age.age_labels(center_dataset=True)), so only within-dataset age
        counts and no intercept / offset is needed. People are split at random into halves A and B; the ridge
        head fitted on A (weighted cells) predicts B and vice versa; loss = mean of the two weighted MSEs."""
        mask = age_mask.bool().view(-1)
        if mask.sum() < 4:
            return z.sum() * 0.0
        d = dataset_idx.view(-1).long()
        onehot = F.one_hot(d, int(d.max().item()) + 1).to(z.dtype)
        mean_d = (onehot.T @ z) / onehot.sum(0).clamp_min(1.0).unsqueeze(1)
        zc = (z - mean_d[d])[mask]
        y = age_target.view(-1)[mask].to(z.dtype)
        w = (torch.ones_like(y) if age_weight is None else age_weight.view(-1)[mask].to(z.dtype))
        p = person.view(-1)[mask].long()
        people = torch.unique(p)
        if len(people) < 4:
            return z.sum() * 0.0
        perm = people[torch.randperm(len(people), device="cpu").to(people.device)]
        in_a = torch.zeros(int(p.max().item()) + 1, dtype=torch.bool, device=p.device)
        in_a[perm[: len(people) // 2]] = True
        in_a = in_a[p]
        if self.pool_person:
            # one row per person: weighted mean of the person's cells in this batch, person target, weight 1
            pid = torch.unique(p, return_inverse=True)[1]
            oh = F.one_hot(pid, len(people)).to(z.dtype) * w.unsqueeze(1)
            tot = oh.sum(0).clamp_min(1e-8)
            zc = (oh.T @ zc) / tot.unsqueeze(1)
            y = (oh.T @ y) / tot
            in_a = (oh.T @ in_a.to(z.dtype)) / tot > 0.5
            w = torch.ones_like(y)
        eye = torch.eye(z.shape[1], dtype=z.dtype, device=z.device)
        losses = []
        for fit, test in ((in_a, ~in_a), (~in_a, in_a)):
            wf, wt = w[fit] / w[fit].sum().clamp_min(1e-8), w[test] / w[test].sum().clamp_min(1e-8)
            zf = zc[fit]
            a = zf.T @ (wf.unsqueeze(1) * zf) + self.ridge_alpha * eye
            b = zf.T @ (wf * y[fit])
            coef = torch.linalg.solve(a.cpu(), b.cpu().unsqueeze(1)).squeeze(1).to(z.device)  # MPS lacks solve
            losses.append((wt * (zc[test] @ coef - y[test]) ** 2).sum())
        return torch.stack(losses).mean()

    def age_loss(self, z: torch.Tensor, age_target: torch.Tensor,
                 age_mask: torch.Tensor, dataset_idx: torch.Tensor | None = None,
                 age_weight: torch.Tensor | None = None, person: torch.Tensor | None = None) -> torch.Tensor:
        """Weighted mean loss over cells with age_mask == 1 (0 if none in the batch).
        age_weight: per-cell weight, e.g. 1 / (cells of the donor) so each donor counts equally (v2).
        person: per-cell person code, needed by the crossfit head (v3)."""
        if self.head == "crossfit":
            if person is None or dataset_idx is None:
                raise ValueError("the crossfit head needs person and dataset_idx")
            return self.crossfit_loss(z, age_target, age_mask, dataset_idx, person, age_weight)
        mask = age_mask.bool().view(-1)
        if mask.sum() == 0:
            return z.sum() * 0.0  # keeps the graph, contributes nothing
        pred = self.predict_age(z[mask], None if dataset_idx is None else dataset_idx.view(-1)[mask])
        target = age_target.view(-1)[mask].float()
        if self.mode == "classification":
            per_cell = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
        else:
            per_cell = F.mse_loss(pred, target, reduction="none")
        if age_weight is None:
            loss = per_cell.mean()
        else:
            w = age_weight.view(-1)[mask].float()
            loss = (w * per_cell).sum() / w.sum().clamp_min(1e-8)
        if self.head_l2 > 0 and self.age_head is not None:
            loss = loss + self.head_l2 * sum((p ** 2).sum() for n, p in self.age_head.named_parameters()
                                             if n.endswith("weight"))
        return loss

    def adversary_loss(self, z: torch.Tensor, dataset_idx: torch.Tensor) -> torch.Tensor:
        """Cross-entropy of the dataset classifier behind the GRL.

        Minimising this trains the classifier, while the reversed gradient pushes
        the encoder to make z uninformative about the dataset.
        """
        if self.dataset_head is None:
            return z.sum() * 0.0
        logits = self.dataset_head(grad_reverse(z, self.grl_alpha))
        return F.cross_entropy(logits, dataset_idx.view(-1).long())

    def forward(self, z, age_target, age_mask, dataset_idx=None,
                lambda_age: float = 1.0, lambda_adv: float = 0.0, age_weight=None, person=None) -> dict:
        l_age = self.age_loss(z, age_target, age_mask, dataset_idx, age_weight, person)
        l_adv = (self.adversary_loss(z, dataset_idx)
                 if (dataset_idx is not None and lambda_adv > 0) else z.sum() * 0.0)
        return {"age_loss": l_age, "adv_loss": l_adv,
                "total": lambda_age * l_age + lambda_adv * l_adv}
