"""FM input path on the cache v2 profile ``eeg_multi``.

``eeg_multi`` (built by physioex) stores every EEG derivation of a night under its 10-20 name at
its native rate (<= 256 Hz), with the same epoch window and labels as ``clean``. Here we only do
the model side: pick the channels an encoder gets, resample each one to the encoder's
``NATIVE_FS`` with :func:`physioex.data.cache_v2.api.resample_night`, and cut ``(B, L, C, T)``
windows. The per-dataset raw channel list lives in physioex (the profile's channel list).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

PROFILE = "eeg_multi"


def open_eeg_multi(dataset, root=None):
    from physioex.data.cache_v2.api import open_cache

    return open_cache(dataset, profile=PROFILE, root=root)


def electrode(name: str) -> str:
    """Active electrode of a stored derivation: ``"C4-M1" -> "C4"``, ``"Fpz-Cz" -> "Fpz"``."""
    return str(name).split("-", 1)[0].strip()


def night_channels(cache, subject: str, channels: Sequence[str] | None = None) -> list[str]:
    """Stored derivation names of ``subject`` to read, in ``channels`` order when given.

    ``eeg_multi`` stores derivations as ``<electrode>-<reference>`` (``C4-M1``, ``F3-M2``,
    ``Fpz-Cz``, ``C3-CLE``). A request is either a stored name (exact match) or a 10-20 electrode
    (``"C4"``), matched case-insensitively against the part before ``-``. When an electrode is
    stored with several references, the first one in the stored order is taken
    (deterministic). Requests with no match are dropped; each stored derivation is used once.
    """
    have = list(cache.channels(subject))
    if channels is None:
        return have
    out: list[str] = []
    for req in channels:
        hit = next((h for h in have if h == req), None)
        if hit is None:
            el = electrode(req).upper()
            hit = next((h for h in have if electrode(h).upper() == el), None)
        if hit is not None and hit not in out:
            out.append(hit)
    return out


def load_eeg_multi_night(
    cache, subject: str, fs_out: float, channels: Sequence[str] | None = None
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """``(x (n_epochs, C, epoch*fs_out) float32, y (n_epochs,) int64, stored names)``.

    ``channels``: 10-20 electrodes or stored names, resolved by :func:`night_channels`.
    """
    from physioex.data.cache_v2.api import resample_night

    names = night_channels(cache, subject, channels)
    if not names:
        raise ValueError(f"{subject}: none of {channels} stored in the eeg_multi profile")
    xs = []
    for ch in names:
        x, fs = cache.signal(subject, ch)
        xs.append(resample_night(np.asarray(x), float(fs), float(fs_out)))
    y = np.asarray(cache.labels(subject)).astype(np.int64)
    return np.stack(xs, axis=1), y, names


def windows(x: np.ndarray, y: np.ndarray, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Non-overlapping ``(B, L, C, T)`` windows (the tail shorter than ``seq_len`` is dropped)."""
    b = len(y) // seq_len
    n = b * seq_len
    xt = torch.from_numpy(np.ascontiguousarray(x[:n])).reshape(b, seq_len, *x.shape[1:])
    return xt, torch.from_numpy(y[:n]).reshape(b, seq_len)


def eeg_multi_windows(
    dataset, subject: str, model, seq_len: int = 21, root=None, cache=None, channels=None
):
    """Windows of one night ready for ``model`` (an FM encoder): ``(x (B,L,C,T), y (B,L))``."""
    c = cache if cache is not None else open_eeg_multi(dataset, root)
    x, y, _ = load_eeg_multi_night(c, subject, float(model.NATIVE_FS), channels)
    return windows(x, y, seq_len)
