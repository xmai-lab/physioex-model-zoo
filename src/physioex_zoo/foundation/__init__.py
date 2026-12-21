"""Foundation-model encoders (``zoo/fm/<name>``), ported from physioex ``cache-v2``.

Install with ``pip install 'physioex-zoo[foundation]'``. Weights come from the authors' sources
at pinned revisions (:mod:`physioex_zoo.foundation.checkpoints`); they are not re-hosted.
Encoder classes are imported lazily: ``from physioex_zoo.foundation import CBraModEncoder``.
"""

from __future__ import annotations

from physioex_zoo.foundation.input import eeg_multi_windows, load_eeg_multi_night
from physioex_zoo.foundation.registry import FMS, encoder_class, entries
from physioex_zoo.foundation.registry import from_pretrained as load_fm

_CLASSES = {s.cls: n for n, s in FMS.items()}

__all__ = [
    "FMS",
    "eeg_multi_windows",
    "encoder_class",
    "entries",
    "load_eeg_multi_night",
    "load_fm",
    "FoundationEncoder",
    *_CLASSES,
]


def __getattr__(attr):
    if attr in _CLASSES:
        return encoder_class(_CLASSES[attr])
    if attr == "FoundationEncoder":
        from physioex_zoo.foundation.base import FoundationEncoder

        return FoundationEncoder
    raise AttributeError(attr)
