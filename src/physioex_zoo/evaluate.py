"""Evaluation API of the zoo: the published in-domain test protocol (voting) on cache v2 nights.

Ported from ``voting()`` in ``physioex/train/bin/train_channelnet_mm.py`` and ``load_multimodal_night()``
in ``physioex/data/clean_cache.py`` (physioex branch ``39-zoo``, ``5e2f1c2``):

* :func:`load_multinight` / :func:`load_multinights`: one night with every modality, read from the
  cache v2 (cache-only), with the v1 multimodal semantics: truncated to the shortest of signals and
  labels, margins trimmed where any modality is fully flat, labels masked where any modality is
  flat or partly flat, EMG resampled to 100 Hz with its band-power offset.
* :func:`voting_eval`: ``L`` offsets ``o = 0..L-1``; for each offset the night is cut in
  non-overlapping windows of ``L`` epochs starting at ``o``; the logits of every window covering an
  epoch are averaged and the argmax is the prediction. Metrics on all scored epochs of all nights.

    from physioex_zoo.pretrained import from_pretrained
    from physioex_zoo.evaluate import load_multinights, voting_eval
    model = from_pretrained("mass/lstm-gru", device="cuda")
    nights, _ = load_multinights("mass_ss01", subjects)
    res = voting_eval(model, nights, L=20)          # {"kappa", "acc", "macro_f1", ...}
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

from physioex_zoo.data import emg_offset_db, flat_epochs, to_100hz

__all__ = [
    "MultiNight",
    "load_multinight",
    "load_multinights",
    "metrics",
    "prepare_multinight",
    "voting_eval",
]

MODALITIES = ("EEG", "EOG", "EMG")
N_CLASSES = 5


@dataclass
class MultiNight:
    dataset: str
    subject: str
    x: dict[str, np.ndarray]  # {m: (n, 3000)} at 100 Hz
    y: np.ndarray  # (n,) int64, -1 = masked
    offset_db: dict[str, float]


def prepare_multinight(
    xs: dict[str, np.ndarray],
    fss: dict[str, float],
    y: np.ndarray,
    dataset: str = "",
    subject: str = "",
) -> tuple[MultiNight | None, str]:
    """v1 multimodal semantics on stored nights ``xs[m] (n_m, fs_m*30)`` and labels ``y``."""
    mods = list(xs)
    for m in mods:
        if m != "EMG" and fss[m] != 100.0:
            return None, f"{m} fs {fss[m]}"
    y = np.asarray(y).astype(np.int64)
    n = min([len(y)] + [len(v) for v in xs.values()])
    if n == 0:
        return None, "empty"
    y = y[:n].copy()
    full = np.zeros(n, bool)
    part = np.zeros(n, bool)
    xs = {m: np.asarray(v[:n]) for m, v in xs.items()}
    for m in mods:
        f, p = flat_epochs(xs[m].astype(np.float32), fss[m])
        full |= f
        part |= p
    keep = np.where(~full)[0]
    if len(keep) == 0:
        return None, "all flat"
    a, b = keep[0], keep[-1] + 1
    y, full, part = y[a:b], full[a:b], part[a:b]
    y[(y < 0) | (y > 4) | full | part] = -1
    if (y >= 0).sum() == 0:
        return None, "no scored epoch"
    out, offs = {}, {}
    for m in mods:
        x = xs[m][a:b]
        if m == "EMG":
            out[m] = to_100hz(x, fss[m]).astype(np.float16)
            offs[m] = emg_offset_db(fss[m])
        else:
            out[m] = x
            offs[m] = 0.0
    return MultiNight(dataset, subject, out, y, offs), "ok"


def load_multinight(
    dataset,
    subject: str,
    modalities: Sequence[str] = MODALITIES,
    profile: str = "clean",
    root: str | Path | None = None,
    cache=None,
) -> tuple[MultiNight | None, str]:
    """One night with every modality from the cache v2: ``(MultiNight or None, reason)``."""
    from physioex.data.cache_v2.api import CacheOnlyError, open_cache

    try:
        c = cache if cache is not None else open_cache(dataset, profile=profile, root=root)
        xs, fss = {}, {}
        for m in modalities:
            xs[m], fss[m] = c.signal(subject, m)
        y = c.labels(subject)
    except CacheOnlyError as e:
        return None, f"cache: {e}"
    name = dataset if isinstance(dataset, str) else str(getattr(c, "dataset", dataset))
    return prepare_multinight(xs, fss, y, name, subject)


def load_multinights(
    dataset,
    subjects: Iterable[str] | None = None,
    modalities: Sequence[str] = MODALITIES,
    profile: str = "clean",
    root: str | Path | None = None,
    log=None,
) -> tuple[list[MultiNight], dict[str, int]]:
    """Multimodal nights of some subjects (default: every subject) and the skip counts per reason."""
    from physioex.data.cache_v2.api import open_cache

    c = open_cache(dataset, profile=profile, root=root)
    nights, skipped = [], {}
    for s in c.subjects if subjects is None else subjects:
        nt, why = load_multinight(dataset, s, modalities, cache=c)
        if nt is None:
            key = why.split(":")[0]
            skipped[key] = skipped.get(key, 0) + 1
        else:
            nights.append(nt)
    if log is not None:
        log(
            f"[physioex_zoo.evaluate] {dataset} {'+'.join(modalities)}: {len(nights)} nights; skipped {skipped}"
        )
    return nights, skipped


def metrics(yt: np.ndarray, yp: np.ndarray) -> dict:
    """Epoch-level metrics over the scored epochs (same definitions as the published run.json)."""
    labels = range(N_CLASSES)
    return {
        "acc": float(accuracy_score(yt, yp)),
        "kappa": float(cohen_kappa_score(yt, yp)),
        "macro_f1": float(f1_score(yt, yp, average="macro", labels=labels)),
        "f1_per_class": [float(v) for v in f1_score(yt, yp, average=None, labels=labels)],
        "confusion": confusion_matrix(yt, yp, labels=labels).tolist(),
        "n_epochs": int(len(yt)),
    }


@torch.no_grad()
def voting_eval(
    model,
    nights: Sequence[MultiNight],
    L: int,
    occlude: Iterable[str] | None = None,
    head: str = "fused",
    device: str | torch.device | None = None,
    bs: int = 64,
    disabled: Iterable[str] = (),
    return_preds: bool = False,
) -> dict:
    """Published voting protocol: ``L`` offsets, logits averaged per epoch, argmax.

    Args:
        model: a ``MultiChannelNet`` (``forward(x, offset_db, occlude) -> (logits, aux, out)``).
        nights: :class:`MultiNight` list; nights shorter than ``L`` are skipped (as in v1).
        L: window length in epochs (the member's ``seq_len``).
        occlude: modalities hidden at test (``None``: all modalities).
        head: ``"fused"`` or a modality (its auxiliary head).
        device: default: the model's device.
        disabled: connection sites switched off.
        return_preds: also ``res["preds"] = [(y_true, y_pred)]`` per evaluated night.
    """
    if device is None:
        device = next(model.parameters()).device
    occlude = set(occlude or ())
    model.eval()
    model.disabled = set(disabled)
    yt_all, yp_all, per_ds = [], [], {}
    try:
        for nt in nights:
            n = len(nt.y)
            if n < L:
                continue
            xs = {
                m: torch.from_numpy(np.asarray(v, dtype=np.float32)).to(device)
                for m, v in nt.x.items()
            }
            votes = torch.zeros(n, N_CLASSES, device=device)
            counts = torch.zeros(n, device=device)
            # windows [o + kL, o + (k+1)L) of every offset o, batched across offsets (same windows as v1)
            starts = torch.tensor(
                [o + k * L for o in range(L) for k in range((n - o) // L)], device=device
            )
            ar = torch.arange(L, device=device)
            for i in range(0, len(starts), bs):
                idx = starts[i : i + bs, None] + ar  # (b, L) epoch indices
                xb = {m: v[idx] for m, v in xs.items()}
                b = idx.shape[0]
                off = {m: torch.full((b,), nt.offset_db[m], device=device) for m in xb}
                occ = (
                    None
                    if not occlude
                    else {m: torch.full((b,), m in occlude, device=device) for m in xb}
                )
                logits, aux, _ = model(xb, off, occ)
                lg = logits if head == "fused" else aux[head]
                votes.index_add_(0, idx.reshape(-1), lg.reshape(-1, N_CLASSES).float())
                counts.index_add_(0, idx.reshape(-1), torch.ones(idx.numel(), device=device))
            yp = (votes / counts.clamp(min=1).unsqueeze(-1)).argmax(-1).cpu().numpy()
            msk = nt.y >= 0
            yt_all.append(nt.y[msk])
            yp_all.append(yp[msk])
            per_ds.setdefault(nt.dataset, []).append(len(yt_all) - 1)
    finally:
        model.disabled = set()
    if not yt_all:
        raise ValueError(f"no night with at least L={L} epochs")
    res = metrics(np.concatenate(yt_all), np.concatenate(yp_all))
    res["nights"] = len(yt_all)
    res["per_dataset"] = {}
    for ds, idx in sorted(per_ds.items()):
        yt = np.concatenate([yt_all[i] for i in idx])
        yp = np.concatenate([yp_all[i] for i in idx])
        res["per_dataset"][ds] = {"kappa": float(cohen_kappa_score(yt, yp)), "nights": len(idx)}
    if return_preds:
        res["preds"] = list(zip(yt_all, yp_all))
    return res
