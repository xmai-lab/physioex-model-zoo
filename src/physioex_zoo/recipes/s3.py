"""Stage S3: fine-tuning of the whole multimodal model from an S1/S2 checkpoint.

New parameters at 1e-4, branches at 1e-5, linear warmup (default one stride-1 pass) then cosine
decay (:func:`~physioex_zoo.recipes.common.warmup_cosine` as ``lr_schedule``), optional L2-SP
penalty towards the starting branch weights (``regularizer``; the reference weights are part of
the recipe ``state_dict``, so ``resume`` keeps them). The starting checkpoint competes for
``best.pt`` (``validate_at_start=True, start_competes=True``).
"""

from __future__ import annotations

import torch

from physioex_zoo.recipes.s2 import MultimodalRecipe


class S3Recipe(MultimodalRecipe):
    stage = "S3"

    def __init__(self, *args, l2sp: float = 0.0, **kw):
        super().__init__(*args, **kw)
        self.l2sp = l2sp
        self.theta0: dict[str, torch.Tensor] | None = None

    def param_groups(self, model):
        groups = super().param_groups(model)
        if self.l2sp > 0 and self.theta0 is None:
            self.theta0 = {n: p.detach().clone() for n, p in model.branches.named_parameters()}
        return groups

    def regularizer(self, model):
        if self.l2sp <= 0:
            return torch.zeros((), device=next(model.parameters()).device)
        return self.l2sp * sum(
            ((p - self.theta0[n]) ** 2).sum() for n, p in model.branches.named_parameters()
        )

    def state_dict(self):
        return {"theta0": self.theta0}

    def load_state_dict(self, d):
        self.theta0 = d.get("theta0")
