"""Input pipeline of the zoo models, read from the PhysioEx cache v2.

Ported from ``physioex/data/clean_cache.py`` (physioex branch ``39-zoo``, ``5e2f1c2``), the v1
loader
the published members were trained with. Nights are read only through
``physioex.data.cache_v2.api`` (cache-only: no raw access) and get the same treatment as in v1:

- fully flat epochs (std < 1e-3 over the epoch) are dropped from the start and the end of the night;
- partly flat epochs (std < 1e-3 over any 1-s segment), inner flat epochs and unscored epochs stay
  in
  the sequence context but are masked (label -1);
- EMG is resampled to 100 Hz as one continuous signal and carries the band correction
  ``offset_db = 10 log10(B / 40)``, ``B = min(100, fs/2) - 10``; EEG/EOG must already be at 100 Hz.

The resampling is :func:`to_100hz`, kept byte-identical to v1 (float32 polyphase,
``limit_denominator(4096)``): ``cache_v2.api.resample_night`` filters in float64, which moves some
samples by one float16 step, and the parity with the v1 tensors is the contract of this module.

Splits of the published members (``{dataset: {train, valid, test}}``, subject ids only) are not
part of the package: :func:`load_split` downloads them from the zoo's Hugging Face repo
(``splits/<name>.json``) at the pinned revision
:data:`physioex_zoo.pretrained.PINNED` (the same as the weights), or reads a local file.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly
from torch.utils.data import Dataset

EPOCH = 3000  # samples per 30-s epoch at 100 Hz
FLAT_STD = 1e-3
MODALITIES = ("EEG", "EOG", "EMG")

__all__ = [
    "EPOCH",
    "FLAT_STD",
    "Night",
    "NightDataset",
    "RandomOffsetSequences",
    "SPLITS",
    "SequenceDataset",
    "class_counts",
    "collate_nights",
    "emg_offset_db",
    "flat_epochs",
    "load_night",
    "load_nights",
    "load_split",
    "prepare_night",
    "split_names",
    "to_100hz",
]


# --------------------------------------------------------------------------------------------------
# Per-night transforms
# --------------------------------------------------------------------------------------------------


def flat_epochs(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """(fully flat, partly flat) masks per epoch: std over the epoch, and over each 1-s segment."""
    full = x.std(1) < FLAT_STD
    seg = int(round(fs))
    n = (x.shape[1] // seg) * seg
    part = (x[:, :n].reshape(len(x), -1, seg).std(2) < FLAT_STD).any(1)
    return full, part & ~full


def to_100hz(x: np.ndarray, fs: float) -> np.ndarray:
    """Whole night (n, T) at fs -> (n, 3000) at 100 Hz, resampled as one continuous signal."""
    # TODO(physioex): switch to physioex.data.cache_v2.api.resample_night once physioex aligns it
    # with
    # v1 (Fraction.limit_denominator(4096), float32 filtering); until then it breaks input parity.
    if fs == 100.0:
        return x.astype(np.float32)
    fr = Fraction(100.0 / fs).limit_denominator(4096)
    y = resample_poly(x.astype(np.float32).reshape(-1), fr.numerator, fr.denominator)
    n = len(x)
    y = np.pad(y, (0, max(0, n * EPOCH - len(y))))[: n * EPOCH]
    return y.reshape(n, EPOCH).astype(np.float32)


def emg_offset_db(fs: float) -> float:
    """Band correction of the EMG band power: 10 log10(B / 40), B = min(100, fs/2) - 10."""
    return float(10 * np.log10((min(100.0, fs / 2) - 10.0) / 40.0))


@dataclass
class Night:
    dataset: str
    subject: str
    x: np.ndarray  # (n, 3000) float16/float32, 100 Hz
    y: np.ndarray  # (n,) int64, -1 = masked
    offset_db: float
    fs: float  # stored sampling rate (before the EMG resampling)


def prepare_night(
    x: np.ndarray, y: np.ndarray, fs: float, modality: str, dataset: str = "", subject: str = ""
) -> tuple[Night | None, str]:
    """v1 semantics on one stored night ``x (n, fs*30)``, ``y (n,)``: ``(Night or None,
    reason)``."""
    y = np.asarray(y).astype(np.int64)
    n = min(len(x), len(y))
    x, y = np.asarray(x[:n]), y[:n]
    full, part = flat_epochs(x.astype(np.float32), fs)
    keep = np.where(~full)[0]
    if len(keep) == 0:
        return None, "all flat"
    a, b = keep[0], keep[-1] + 1  # trim the zeroed lights-off/on margins
    x, y, full, part = x[a:b], y[a:b].copy(), full[a:b], part[a:b]
    y[(y < 0) | (y > 4) | full | part] = -1
    if (y >= 0).sum() == 0:
        return None, "no scored epoch"
    offset = 0.0
    if modality == "EMG":
        x = to_100hz(x, fs).astype(np.float16)
        offset = emg_offset_db(fs)
    elif fs != 100.0:
        return None, f"fs {fs}"
    return Night(dataset, subject, x, y, offset, fs), "ok"


def load_night(
    dataset,
    subject: str,
    modality: str,
    profile: str = "clean",
    root: str | Path | None = None,
    cache=None,
) -> tuple[Night | None, str]:
    """One night of one modality from the cache v2: ``(Night or None, reason)``.

    ``dataset``: a v2 folder key or registry name (``"mass_ss01"``, ``"shhs_visit1"``); ``root``:
    the
    v2 root (default ``$PHYSIOEX_CACHE_DIR/v2``); ``cache``: an already opened ``CacheV2`` (skips
    ``open_cache``). Missing subjects or channels come back as ``None`` with the reason.
    """
    from physioex.data.cache_v2.api import CacheOnlyError, open_cache

    try:
        c = cache if cache is not None else open_cache(dataset, profile=profile, root=root)
        x, fs = c.signal(subject, modality)
        y = c.labels(subject)
    except CacheOnlyError as e:
        return None, f"cache: {e}"
    name = dataset if isinstance(dataset, str) else str(getattr(c, "dataset", dataset))
    return prepare_night(x, y, fs, modality, name, subject)


def load_nights(
    dataset,
    modality: str,
    subjects: Sequence[str] | None = None,
    profile: str = "clean",
    root: str | Path | None = None,
    log=None,
) -> tuple[list[Night], dict[str, int]]:
    """Nights of some subjects (default: every kept subject) and the skip counts per reason."""
    from physioex.data.cache_v2.api import open_cache

    c = open_cache(dataset, profile=profile, root=root)
    nights, skipped = [], {}
    for s in c.subjects if subjects is None else subjects:
        nt, why = load_night(dataset, s, modality, cache=c)
        if nt is None:
            key = why.split(":")[0]
            skipped[key] = skipped.get(key, 0) + 1
        else:
            nights.append(nt)
    if log is not None:
        log(f"[physioex_zoo.data] {dataset} {modality}: {len(nights)} nights; skipped {skipped}")
    return nights, skipped


# --------------------------------------------------------------------------------------------------
# Datasets
# --------------------------------------------------------------------------------------------------


class SequenceDataset(Dataset):
    """Windows of L consecutive epochs. stride < L for training; eval windows tile each night (last
    one aligned to the end), and ``windows`` keeps (night, start) so predictions can be put back per
    epoch. Items: ``(x (L, 3000) float32, y (L,) int64, offset_db () float32)``."""

    def __init__(self, nights: list[Night], seq_len: int = 21, stride: int | None = None):
        self.nights, self.L = nights, seq_len
        stride = stride or seq_len
        self.windows: list[tuple[int, int]] = []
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
        x = torch.from_numpy(np.array(nt.x[s : s + self.L], dtype=np.float32))
        y = torch.from_numpy(nt.y[s : s + self.L])
        return x, y, torch.tensor(nt.offset_db, dtype=torch.float32)


class RandomOffsetSequences(Dataset):
    """Training windows re-cut at every pass (TinySleepNet-style sequence augmentation).

    ``set_epoch(k)`` draws one offset o ~ U[0, L) per night and cuts non-overlapping windows
    starting
    at o; the epochs before o and after the last full window are covered by one extra window aligned
    to the night start / end, so every epoch is seen at least once per pass (twice at most, only at
    the night edges). Each window is read from the contiguous night signal shifted by a random
    number
    of samples in [-max_shift, max_shift], clamped to the night; labels are unchanged. Workers must
    be re-created after ``set_epoch`` (build a new DataLoader every pass)."""

    def __init__(self, nights: list[Night], seq_len: int = 20, max_shift: int = 300, seed: int = 0):
        self.nights, self.L, self.max_shift, self.seed = nights, seq_len, max_shift, seed
        self.windows: list[tuple[int, int]] = []
        self.set_epoch(0)

    def set_epoch(self, k: int):
        rng = np.random.default_rng(self.seed + k)
        L, self.windows = self.L, []
        for i, nt in enumerate(self.nights):
            n = len(nt.y)
            if n < L:
                continue
            o = int(rng.integers(0, L))
            starts = list(range(o, n - L + 1, L))
            if o > 0:
                starts.insert(0, 0)
            if not starts or starts[-1] + L < n:
                starts.append(n - L)
            self.windows += [(i, s) for s in starts if (nt.y[s : s + L] >= 0).any()]

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, j):
        i, s = self.windows[j]
        nt = self.nights[i]
        E = nt.x.shape[1]
        a = s * E
        if self.max_shift > 0:
            a += int(torch.randint(-self.max_shift, self.max_shift + 1, ()))  # distinct per worker
            a = min(max(a, 0), (len(nt.y) - self.L) * E)
        flat = nt.x.reshape(-1)
        x = np.array(flat[a : a + self.L * E], dtype=np.float32).reshape(self.L, E)
        return (
            torch.from_numpy(x),
            torch.from_numpy(nt.y[s : s + self.L]),
            torch.tensor(nt.offset_db, dtype=torch.float32),
        )


class NightDataset(Dataset):
    """Whole nights, for models that read a full night at once. Items:
    ``(x (n, 3000) float32, y (n,) int64, offset_db () float32)``; batch them with
    :func:`collate_nights` (zero padding, label -1, ``lengths``). ``max_len`` cuts longer nights
    into consecutive chunks of at most ``max_len`` epochs (``chunks`` keeps (night, start))."""

    def __init__(self, nights: list[Night], max_len: int | None = None):
        self.nights, self.max_len = nights, max_len
        self.chunks: list[tuple[int, int, int]] = []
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
        x = torch.from_numpy(np.array(nt.x[s:e], dtype=np.float32))
        return x, torch.from_numpy(nt.y[s:e]), torch.tensor(nt.offset_db, dtype=torch.float32)

    @property
    def lengths(self) -> list[int]:
        return [e - s for _, s, e in self.chunks]


def collate_nights(items) -> dict[str, torch.Tensor]:
    """Pad a list of ``NightDataset`` items: ``{"x" (B, T, E), "y" (B, T) -1-padded, "off" (B,),
    "lengths" (B,)}``."""
    lengths = [len(it[1]) for it in items]
    T, E = max(lengths), items[0][0].shape[1]
    x = torch.zeros(len(items), T, E, dtype=torch.float32)
    y = torch.full((len(items), T), -1, dtype=torch.int64)
    for b, (xi, yi, _) in enumerate(items):
        x[b, : len(yi)], y[b, : len(yi)] = xi, yi
    off = torch.stack([it[2] for it in items])
    return {"x": x, "y": y, "off": off, "lengths": torch.tensor(lengths)}


def class_counts(nights: list[Night]) -> np.ndarray:
    c = np.zeros(5, np.int64)
    for nt in nights:
        v = nt.y[nt.y >= 0]
        c += np.bincount(v, minlength=5)
    return c


# --------------------------------------------------------------------------------------------------
# Splits (package data)
# --------------------------------------------------------------------------------------------------


SPLITS = ("mass_fold0", "shhs1")


def split_names() -> list[str]:
    """Names of the published split files (``mass_fold0``, ``shhs1``)."""
    return list(SPLITS)


def load_split(
    name: str, path: str | Path | None = None, revision: str | None = None
) -> dict[str, dict[str, list[str]]]:
    """``{dataset: {"train", "valid", "test": [subject ids]}}`` of a published split.

    Args:
        name: ``mass_fold0`` or ``shhs1``.
        path: a local split file (or a folder holding ``<name>.json``); no download then.
        revision: HF revision (default :data:`physioex_zoo.pretrained.PINNED`).

    The file is fetched with ``huggingface_hub.hf_hub_download`` from ``splits/<name>.json`` of the
    zoo's HF repo; access needs a Hugging Face token with read rights on that repo.
    """
    if path is not None:
        p = Path(path)
        if p.is_dir():
            p = p / f"{name}.json"
        return json.loads(p.read_text())
    if name not in SPLITS:
        raise KeyError(f"no split {name!r}; published: {list(SPLITS)}")
    from huggingface_hub import hf_hub_download

    from physioex_zoo import registry
    from physioex_zoo.pretrained import PINNED

    f = hf_hub_download(
        repo_id=registry.hf_repo(),
        filename=f"splits/{name}.json",
        revision=revision or PINNED,
    )
    return json.loads(Path(f).read_text())
