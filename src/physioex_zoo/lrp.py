"""LRP adapters exposed to physioex through the ``physioex.lrp_adapters`` entry point.

The zoo carries its own copies of the softmax poolings of physioex
(:class:`physioex_zoo.layers.AttentionLayer`, :class:`physioex_zoo.layers.AttentionPooling`).
physioex matches its built-in adapters by qualified class name, so the zoo registers the same
CP-LRP adapters for its classes. :class:`StackedView` gives a multimodal zoo model the
single-tensor interface that :class:`physioex.explain.lrp.ModelLRP` and
:func:`physioex.models.embed.extract_embeddings` expect.
"""

from __future__ import annotations

import torch
from torch import nn


def register() -> None:
    """Register the zoo's LRP adapters with physioex (called lazily by physioex)."""
    from physioex.explain.lrp.model import register_lrp_adapter
    from physioex.explain.lrp.pooling import LRPAttentionLayer, LRPAttentionPooling

    from physioex_zoo.layers import AttentionLayer, AttentionPooling

    register_lrp_adapter(AttentionLayer, LRPAttentionLayer)
    register_lrp_adapter(AttentionPooling, LRPAttentionPooling)


class StackedView(nn.Module):
    """``x (B, L, M, 3000)`` -> fused logits ``(B, L, 5)`` of a ``MultiChannelNet``, modalities in
    ``model.mods`` order; ``encode(x)`` -> the fused-head input ``(B, L, M * dim)``."""

    def __init__(self, model: nn.Module, offset_db: dict | None = None):
        super().__init__()
        self.model, self.offset_db = model, offset_db or {}

    def _inputs(self, x):
        xs = {m: x[:, :, k] for k, m in enumerate(self.model.mods)}
        off = {
            m: torch.full((x.shape[0],), float(v), device=x.device)
            for m, v in self.offset_db.items()
        }
        return xs, (off or None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xs, off = self._inputs(x)
        return self.model(xs, off)[0]

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        xs, off = self._inputs(x)
        _, _, out = self.model(xs, off)
        last = self.model.n_gru
        return torch.cat([out[f"{m}.G{last}"] for m in self.model.mods], -1)
