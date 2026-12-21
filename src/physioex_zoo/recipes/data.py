"""Multimodal batches for the recipes, built on :mod:`physioex_zoo.data` (one ``Night`` per modality).

:func:`align_nights` joins the per-modality nights of one subject on a common epoch range (the
intersection of the per-modality trimmed ranges; an epoch is scored only if every modality scores
it) so that the windows of :class:`physioex_zoo.data.SequenceDataset` are the same epochs in every
modality.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from physioex_zoo.data import Night


@dataclass
class MultiNight:
    dataset: str
    subject: str
    x: dict  # {m: (n, 3000)}
    y: np.ndarray  # (n,)
    offset_db: dict  # {m: float}


def align_nights(per_mod: dict[str, list[Night]], mods: Sequence[str]) -> list[MultiNight]:
    """Join ``{m: [Night]}`` by subject. Nights carry no absolute start, so the ranges are aligned on
    the shortest night (the trim of ``prepare_night`` removes only flat margins)."""
    by = {m: {nt.subject: nt for nt in per_mod[m]} for m in mods}
    out = []
    for s in sorted(set.intersection(*(set(v) for v in by.values()))):
        n = min(len(by[m][s].y) for m in mods)
        y = by[mods[0]][s].y[:n].copy()
        for m in mods[1:]:
            y[by[m][s].y[:n] < 0] = -1
        if (y >= 0).any():
            out.append(
                MultiNight(
                    by[mods[0]][s].dataset,
                    s,
                    {m: by[m][s].x[:n] for m in mods},
                    y,
                    {m: float(by[m][s].offset_db) for m in mods},
                )
            )
    return out


class MultiSequenceDataset(Dataset):
    """Windows of L consecutive epochs in every modality: items ``(x {m: (L, 3000)}, y (L,),
    offset_db {m: ()})``. ``stride < L`` for training; eval windows tile each night."""

    def __init__(self, nights: list[MultiNight], seq_len: int = 20, stride: int | None = None):
        self.nights, self.L = nights, seq_len
        stride = stride or seq_len
        self.windows = []
        for k, nt in enumerate(nights):
            n = len(nt.y)
            if n < seq_len:
                continue
            starts = list(range(0, n - seq_len + 1, stride))
            if starts[-1] != n - seq_len:
                starts.append(n - seq_len)
            self.windows += [(k, s) for s in starts if (nt.y[s : s + seq_len] >= 0).any()]

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, i):
        k, s = self.windows[i]
        nt = self.nights[k]
        x = {
            m: torch.from_numpy(np.array(v[s : s + self.L], dtype=np.float32))
            for m, v in nt.x.items()
        }
        off = {m: torch.tensor(v, dtype=torch.float32) for m, v in nt.offset_db.items()}
        return x, torch.from_numpy(nt.y[s : s + self.L]), off


def collate_mm(items) -> dict:
    """``MultiSequenceDataset`` items -> ``{"x": {m: (B, L, 3000)}, "offset_db": {m: (B,)},
    "labels": (B, L)}``."""
    mods = list(items[0][0])
    return {
        "x": {m: torch.stack([it[0][m] for it in items]) for m in mods},
        "offset_db": {m: torch.stack([it[2][m] for it in items]) for m in mods},
        "labels": torch.stack([it[1] for it in items]),
    }


class MultiNightDataset(Dataset):
    """Whole multimodal nights (``max_len`` cuts longer ones); batch with :func:`collate_mm_nights`."""

    def __init__(self, nights: list[MultiNight], max_len: int | None = None):
        self.nights = nights
        self.chunks = []
        for k, nt in enumerate(nights):
            n = len(nt.y)
            step = max_len or n
            for s in range(0, n, step):
                e = min(n, s + step)
                if (nt.y[s:e] >= 0).any():
                    self.chunks.append((k, s, e))

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, i):
        k, s, e = self.chunks[i]
        nt = self.nights[k]
        x = {m: torch.from_numpy(np.array(v[s:e], dtype=np.float32)) for m, v in nt.x.items()}
        off = {m: torch.tensor(v, dtype=torch.float32) for m, v in nt.offset_db.items()}
        return x, torch.from_numpy(nt.y[s:e]), off


def collate_mm_nights(items) -> dict:
    """Zero-padded nights: ``{"x": {m: (B, T, E)}, "offset_db": {m: (B,)}, "labels": (B, T)
    -1-padded, "lengths": (B,)}``."""
    mods = list(items[0][0])
    lengths = [len(it[1]) for it in items]
    T, B = max(lengths), len(items)
    E = items[0][0][mods[0]].shape[1]
    x = {m: torch.zeros(B, T, E) for m in mods}
    y = torch.full((B, T), -1, dtype=torch.int64)
    for b, (xi, yi, _) in enumerate(items):
        for m in mods:
            x[m][b, : len(yi)] = xi[m]
        y[b, : len(yi)] = yi
    off = {m: torch.stack([it[2][m] for it in items]) for m in mods}
    return {"x": x, "offset_db": off, "labels": y, "lengths": torch.tensor(lengths)}
