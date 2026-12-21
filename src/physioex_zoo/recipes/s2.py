"""Stages S2 (and S1 late fusion) of the multimodal model: branches frozen, new parameters trained.

Port of ``train_channelnet_mm.py`` (physioex-channelnet ``39-zoo``, 5e2f1c2). Batches are dicts
(:func:`physioex_zoo.recipes.data.collate_mm`)::

    {"x": {m: (B, L, 3000)}, "offset_db": {m: (B,)}, "labels": (B, L)}

``on_batch`` draws the occlusion mask (accuracy-weighted, ``p_m = scale * kappa_m / max kappa``)
on the device before the forward pass, as the original loop did. Loss =
``CE(fused) + aux * sum_m CE(aux_m)``. ``eval_variants`` gives the modality subsets, the
connection-point ablations and each branch alone (see :func:`~physioex_zoo.recipes.common.modality_variants`).

Learning rates (``STAGE_LR``): S1/S2 new parameters 1e-3, branches frozen (``requires_grad``
off and ``frozen_branches`` on, set by ``param_groups`` so a bare ``Trainer.fit`` is right).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from physioex_zoo.fusion import MODALITIES, occlusion_probs, point_names, sample_occlusion
from physioex_zoo.recipes.common import ce, flat_ce, modality_variants

STAGE_LR = {"S1": (1e-3, None), "S2": (1e-3, None), "S3": (1e-4, 1e-5)}  # (new params, branches)


class MultimodalRecipe:
    """Common part of the multimodal stages; ``stage`` sets the learning rates and the freezing."""

    stage = "S2"

    def __init__(
        self,
        mods: Sequence[str] = MODALITIES,
        points: Sequence[str] = (),
        kappa: dict[str, float] | None = None,
        occlusion: bool = True,
        occ_scale: float = 0.5,
        aux: float = 0.3,
        lr_new: float | None = None,
        lr_branch: float | None = None,
        n_lstm: int = 4,
        n_gru: int = 4,
    ):
        self.mods = list(mods)
        self.sites = point_names(set(points), n_lstm, n_gru)
        self.aux = aux
        self.probs = occlusion_probs(kappa, occ_scale) if occlusion and kappa else None
        default_new, default_branch = STAGE_LR[self.stage]
        self.lr_new = lr_new if lr_new is not None else default_new
        self.lr_branch = lr_branch if lr_branch is not None else default_branch
        self.loss_fn = ce()

    # ---- forward / loss ------------------------------------------------------------------------
    def forward(self, model, batch, variant=None):
        v = variant or {}
        occ = batch.get("occlude")
        if v.get("occlude"):
            B = batch["labels"].shape[0]
            dev = batch["labels"].device
            occ = {m: torch.full((B,), m in v["occlude"], device=dev) for m in self.mods}
        model.disabled = set(v.get("disabled", ()))
        try:
            return model(batch["x"], batch.get("offset_db"), occ)
        finally:
            model.disabled = set()

    def loss(self, outputs, batch):
        logits, aux, _ = outputs
        y = batch["labels"]
        loss = flat_ce(self.loss_fn, logits, y)
        if self.aux > 0:
            extra = sum(flat_ce(self.loss_fn, aux[m], y) for m in self.mods)
            return loss + self.aux * extra, {"aux_loss": float(extra)}
        return loss

    def predictions(self, outputs, batch, variant=None):
        logits, aux, _ = outputs
        head = (variant or {}).get("head", "fused")
        return (logits if head == "fused" else aux[head]), batch["labels"]

    # ---- optimisation ---------------------------------------------------------------------------
    def param_groups(self, model):
        train_branches = self.lr_branch is not None
        model.frozen_branches = not train_branches  # S1/S2: frozen branches run without dropout
        for p in model.branch_parameters():
            p.requires_grad_(train_branches)
        groups = [{"params": model.new_parameters(), "lr": self.lr_new}]
        if train_branches:
            groups.append({"params": model.branch_parameters(), "lr": self.lr_branch})
        return groups

    def on_batch(self, batch, step):
        if self.probs is not None:
            y = batch["labels"]
            batch = dict(
                batch, occlude=sample_occlusion(y.shape[0], self.probs, self.mods, y.device)
            )
        return batch

    def eval_variants(self):
        return modality_variants(self.mods, self.sites)

    def on_validation(self, model, metrics, state) -> dict[str, Any]:
        return {"gates": model.gates()} if hasattr(model, "gates") else {}


class S2Recipe(MultimodalRecipe):
    """S2 (connections): branches frozen, gates + W + fused head trained at 1e-3.
    With ``points=()`` this is S1 late fusion (fused head only)."""

    stage = "S2"
