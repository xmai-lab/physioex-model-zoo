"""Shared pieces of the zoo recipes: loss, learning-rate schedules, variant helpers.

Learning-rate schedules are plain ``f(units, budget) -> factor`` callables for the ``lr_schedule``
argument of :func:`physioex.train.engine.fit`. The engine sets ``lr = base_lr * f(units)`` before
each optimizer step; the original loops used ``LambdaLR(opt, f)`` stepped after each optimizer
step, which gives the same factor ``f(k)`` at step ``k``.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import Any

import torch

N_CLASSES = 5


def ce(weight: torch.Tensor | None = None) -> torch.nn.CrossEntropyLoss:
    return torch.nn.CrossEntropyLoss(weight=weight, ignore_index=-1)


def flat_ce(crit, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return crit(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))


def constant(units: int = 0, budget: int = 0) -> float:
    return 1.0


def cosine(total: int):
    """``0.5 (1 + cos(pi min(k, T) / T))`` (``--sched cosine`` of the original loops)."""

    def f(units: int, budget: int = 0) -> float:
        return 0.5 * (1 + math.cos(math.pi * min(units, total) / total))

    return f


def warmup_cosine(warm: int, total: int):
    """S3: linear warmup over ``warm`` steps, then cosine decay to ``total`` (original ``lr_factor``)."""

    def f(units: int, budget: int = 0) -> float:
        if units < warm:
            return (units + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (units - warm) / max(1, total - warm)))

    return f


def warmup_cosine_fraction(warmup_frac: float):
    """Whole-night: schedule on the fraction ``units / budget`` of labelled epochs seen."""

    def f(units: int, budget: int) -> float:
        frac, w = units / budget, warmup_frac
        return (
            (frac + 1e-9) / w if frac < w else 0.5 * (1 + math.cos(math.pi * (frac - w) / (1 - w)))
        )

    return f


def modality_variants(mods: Sequence[str], sites: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Test-time variants of the multimodal loop: every proper subset of modalities (the others
    occluded), each connection point (F/E/Q) switched off, and each branch alone (all connections
    off, its auxiliary head)."""
    out: dict[str, dict[str, Any]] = {}
    for r in range(1, len(mods)):
        for keep in itertools.combinations(mods, r):
            out[f"subset:{'+'.join(keep)}"] = {"occlude": set(mods) - set(keep)}
    for pt in ("F", "E", "Q"):
        off = [s for s in sites if s.startswith(pt)]
        if off:
            out[f"ablation:{pt}"] = {"disabled": set(off)}
    for m in mods:
        out[f"alone:{m}"] = {"disabled": set(sites), "head": m}
    return out
