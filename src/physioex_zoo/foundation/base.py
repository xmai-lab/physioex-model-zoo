"""Base class for foundation model encoders.

Adapts a pretrained single-epoch encoder to return embeddings:
    (B, L, C, T) -> (B, L, D)

No classification head. Each model declares two class attributes:

- ``NATIVE_FS``         — the sampling rate the encoder was pretrained at (Hz); the zoo input
  path (:mod:`physioex_zoo.foundation.input`) resamples the cache v2 ``eeg_multi`` profile to it.
- ``CHANNEL_STRATEGY``  — how the model handles channels internally:
    - ``"first"`` — uses only the first channel (TF-C)
    - ``"pad_fixed"`` — zero-pads to a fixed count (SleepFM → 10, BIOT → 16)
    - ``"layout"`` — maps to a named channel layout (BENDR → 20)
    - ``"all"`` — uses all input channels as-is (CBraMod, LaBraM)

Usage::

    from physioex_zoo.foundation import load_fm, eeg_multi_windows

    model = load_fm("cbramod", channel_names=["C3", "C4"])   # prints the original licence
    x, y = eeg_multi_windows("hmc", subject, model, seq_len=21)
    embeddings = model(x)  # (B, L, D)

Ported from physioex ``cache-v2`` (``physioex/models/foundation_base.py``); the v1 data helpers
(``get_pipeline`` / ``get_dataset``) are not ported: data come from the cache v2 ``eeg_multi`` profile.
"""
from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn

logger = logging.getLogger("physioex.foundation")


class FoundationEncoder(nn.Module):
    """Abstract adapter: frozen encoder that returns embeddings.

    Subclasses implement:
      - ``_build_encoder(**kwargs)``  -> nn.Module (the pretrained encoder)
      - ``_get_embedding_dim()``      -> int
      - ``_load_pretrained(path)``    -> None (load checkpoint into self.encoder)
      - ``_encode(x)``               -> (B, D) embeddings from (B, C', T') input
      - ``_preprocess(x)``           -> (B, C', T') (optional: resampling, channel mapping)

    The wrapper handles:
      - Reshaping (B, L, C, T) -> (B*L, C, T) before encoding
      - Freezing all encoder parameters
      - Reshaping output back to (B, L, D)
    """

    # ── Subclass class attributes ────────────────────────────────────

    MODEL_NAME: str = "foundation"

    # Sampling rate the encoder was pretrained at (Hz)
    NATIVE_FS: Optional[float] = None

    # How this model handles channels internally:
    #   "first"     — uses only channel 0, ignores rest (BIOT, TF-C)
    #   "pad_fixed" — zero-pads to a fixed count (SleepFM → 10, BIOT → 16)
    #   "layout"    — maps to named layout (BENDR → 20-ch 10-20 system)
    #   "all"       — uses all channels as provided (CBraMod, LaBraM)
    CHANNEL_STRATEGY: str = "all"

    def __init__(
        self,
        in_chan: int,
        checkpoint_path: str | None = None,
        **kwargs,
    ):
        super().__init__()
        self.in_chan = in_chan

        # Subclass builds the encoder
        self.encoder = self._build_encoder(in_chan=in_chan, **kwargs)
        self.embedding_dim = self._get_embedding_dim()

        # Load pretrained weights
        self._load_pretrained(checkpoint_path)

        # Freeze encoder
        self._freeze_encoder()

    def _freeze_encoder(self):
        """Freeze all encoder parameters."""
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.encoder.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, L, C, T) -> (B, L, D) embeddings."""
        B, L, C, T = x.shape
        x = x.reshape(B * L, C, T)
        x = self._preprocess(x)
        with torch.no_grad():
            emb = self._encode(x)  # (B*L, D)
        return emb.reshape(B, L, -1)  # (B, L, D)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Alias for forward() - compatibility with embed.py."""
        return self.forward(x)

    # ── Subclass hooks ──────────────────────────────────────────────

    def _build_encoder(self, **kwargs) -> nn.Module:
        raise NotImplementedError

    def _get_embedding_dim(self) -> int:
        raise NotImplementedError

    def _load_pretrained(self, checkpoint_path: str | None) -> None:
        raise NotImplementedError

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C', T') -> (B, D) embeddings."""
        raise NotImplementedError

    def _preprocess(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, T) -> (B, C', T') with resampling / channel mapping.

        Default: mean-center only.
        """
        return x - x.mean(dim=-1, keepdim=True)
