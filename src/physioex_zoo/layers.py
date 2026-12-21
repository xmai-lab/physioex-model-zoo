# ruff: noqa
# fmt: off
"""Helpers copied verbatim from physioex 5e2f1c2: ``AttentionLayer`` (physioex.models.seqsleepnet) and
``PositionalEncoding``, ``AttentionPooling``, ``EpochTransformer``, ``SequenceTransformer``, ``SleepTransformer``
(physioex.models.sleeptransformer). The zoo does not import deprecated physioex model modules."""

import math

import torch
from torch import nn


class AttentionLayer(nn.Module):
    def __init__(
        self,
        hidden_size,
        attention_size: int = 32,
        time_major: bool = False,
    ):
        super().__init__()

        W_omega = torch.zeros((hidden_size, attention_size), dtype=torch.float32)
        b_omega = torch.zeros((attention_size), dtype=torch.float32)
        u_omega = torch.zeros((attention_size), dtype=torch.float32)

        self.W_omega = nn.Parameter(W_omega)
        self.b_omega = nn.Parameter(b_omega)
        self.u_omega = nn.Parameter(u_omega)

        nn.init.normal_(self.W_omega, std=0.1)
        nn.init.normal_(self.b_omega, std=0.1)
        nn.init.normal_(self.u_omega, std=0.1)

    def forward(self, x, r_alphas=False):
        batch_size, sequence_length, hidden_size = x.size()

        v = torch.tanh(
            torch.matmul(
                torch.reshape(x, [batch_size * sequence_length, hidden_size]),
                self.W_omega,
            )
            + torch.reshape(self.b_omega, [1, -1])
        )
        vu = torch.matmul(v, torch.reshape(self.u_omega, [-1, 1]))
        exps = torch.reshape(torch.exp(vu), [-1, sequence_length])
        alphas = exps / torch.reshape(torch.sum(exps, 1), [-1, 1])

        output = torch.sum(
            x * torch.reshape(alphas, [batch_size, sequence_length, 1]), 1
        )
        if r_alphas:
            return output, alphas
        return output


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding (Vaswani et al. 2017)."""

    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x):
        # x: (B, seq_len, d_model)
        return x + self.pe[:, : x.size(1)]


class AttentionPooling(nn.Module):
    """Attention-based pooling over the time dimension.

    Computes a weighted combination of the input sequence using a
    learnable attention vector, collapsing (B, T, D) → (B, D).
    """

    def __init__(self, d_model: int, attention_size: int = 128):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(d_model, attention_size),
            nn.Tanh(),
            nn.Linear(attention_size, 1, bias=False),
        )

    def forward(self, x):
        # x: (B, T, D)
        weights = self.attention(x)  # (B, T, 1)
        weights = torch.softmax(weights, dim=1)
        return (x * weights).sum(dim=1)  # (B, D)


class EpochTransformer(nn.Module):
    """Epoch-level transformer encoder.

    Processes a single epoch's spectrogram (T time frames × F freq bins)
    through a transformer and attention-pools to a single embedding vector.

    Input:  (B, C, T, F) — C channels, T=29 time frames, F=129 freq bins
    Output: (B, d_model) — epoch embedding
    """

    def __init__(
        self,
        d_model: int = 128,
        in_chan: int = 1,
        n_heads: int = 8,
        n_layers: int = 4,
        d_ff: int = 1024,
        dropout: float = 0.1,
        attention_size: int = 128,
    ):
        super().__init__()
        self.in_chan = in_chan
        self.freq_dim = d_model              # per-channel truncation target
        self.d_model = d_model * in_chan      # transformer hidden dimension

        self.pe = PositionalEncoding(self.d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.attention_pool = AttentionPooling(self.d_model, attention_size)

    def forward(self, x):
        # x: (B, C, T, F) — spectrogram
        B, C, T, F = x.shape

        # Truncate frequency bins per channel, then concatenate
        x = x[..., : self.freq_dim]  # (B, C, T, freq_dim)
        x = x.permute(0, 2, 1, 3).reshape(B, T, C * self.freq_dim)  # (B, T, d_model)

        x = self.pe(x)
        x = self.encoder(x)  # (B, T, d_model)
        x = self.attention_pool(x)  # (B, d_model)

        return x


class SequenceTransformer(nn.Module):
    """Sequence-level transformer encoder.

    Processes a sequence of epoch embeddings through a transformer.

    Input:  (B, L, d_model) — L epoch embeddings
    Output: (B, L, d_model) — contextualized epoch embeddings
    """

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 8,
        n_layers: int = 4,
        d_ff: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.pe = PositionalEncoding(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

    def forward(self, x):
        # x: (B, L, d_model)
        x = self.pe(x)
        x = self.encoder(x)
        return x


class SleepTransformer(nn.Module):
    """SleepTransformer (Phan et al. 2022).

    Sequence-to-sequence sleep staging model based entirely on transformers.
    Processes spectrogram input through an epoch-level transformer and a
    sequence-level transformer, then classifies each epoch with a 2-layer
    FC head.

    Input:  (B, L, C, T, F) — spectrograms (e.g. from "seqsleepnet" preset)
    Output: (B, L, n_classes) — per-epoch logits

    Args:
        n_classes: Number of sleep stages (default 5).
        in_chan: Number of input channels (default 1).
        d_model: Transformer hidden dimension (default 128).
        n_heads: Number of attention heads (default 8).
        n_epoch_layers: Epoch transformer layers (default 4).
        n_seq_layers: Sequence transformer layers (default 4).
        d_ff: Feedforward dimension (default 1024).
        d_clf: Classification head hidden size (default 1024).
        dropout: Dropout rate (default 0.1).
        attention_size: Attention pooling hidden size (default 128).
    """

    def __init__(
        self,
        n_classes: int = 5,
        in_chan: int = 1,
        d_model: int = 128,
        n_heads: int = 8,
        n_epoch_layers: int = 4,
        n_seq_layers: int = 4,
        d_ff: int = 1024,
        d_clf: int = 1024,
        dropout: float = 0.1,
        attention_size: int = 128,
    ):
        super().__init__()
        self.n_classes = n_classes
        self.d_model = d_model
        self.in_chan = in_chan

        # Epoch transformer: truncates each channel to d_model, concatenates → d_model*in_chan
        hidden_d = d_model * in_chan

        self.epoch_encoder = EpochTransformer(
            d_model=d_model,
            in_chan=in_chan,
            n_heads=n_heads,
            n_layers=n_epoch_layers,
            d_ff=d_ff,
            dropout=dropout,
            attention_size=attention_size,
        )

        self.sequence_encoder = SequenceTransformer(
            d_model=hidden_d,
            n_heads=n_heads,
            n_layers=n_seq_layers,
            d_ff=d_ff,
            dropout=dropout,
        )

        # Paper: two FC layers of 1024 with ReLU, then linear to n_classes
        self.classifier = nn.Sequential(
            nn.Linear(hidden_d, d_clf),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(d_clf, d_clf),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(d_clf, n_classes),
        )

    def encode(self, x):
        """Encode input spectrograms to per-epoch embeddings.

        Args:
            x: (B, L, C, T, F) spectrogram input.

        Returns:
            (B, L, d_model) contextualized epoch embeddings.
        """
        B, L, C, T, F = x.shape

        # Encode each epoch independently
        x = x.reshape(B * L, C, T, F)
        x = self.epoch_encoder(x)  # (B*L, d_model)
        x = x.reshape(B, L, -1)  # (B, L, d_model)

        # Contextualize with sequence transformer
        x = self.sequence_encoder(x)  # (B, L, d_model)

        return x

    def forward(self, x):
        """Forward pass.

        Args:
            x: (B, L, C, T, F) spectrogram input.

        Returns:
            (B, L, n_classes) per-epoch logits.
        """
        embeddings = self.encode(x)  # (B, L, d_model)

        # Classify each epoch
        B, L, D = embeddings.shape
        logits = self.classifier(embeddings.reshape(B * L, D))  # (B*L, n_classes)
        logits = logits.reshape(B, L, -1)  # (B, L, n_classes)

        return logits


# ================================================================================ C2 adapters (physioex_zoo only)
# Mixins without parameters or buffers: they add ``input_spec``, ``n_classes`` and ``stage(batch)`` (the physioex
# C2 ``SleepStager`` protocol) and leave state_dicts, init order and ``forward`` of the ported models unchanged.
# ``seq_len`` is the training window (epochs per sample); ``None`` until a registry entry sets it.
FS = 100.0                                         # every zoo model reads 100 Hz, 3000-sample epochs


def _offset(batch, modality):
    """Per-channel offset_db from a batch: ``batch["offset_db"]`` is {channel: (B,)}, a (B,) tensor or absent."""
    off = batch.get("offset_db") if isinstance(batch, dict) else None
    if off is None:
        return None
    if isinstance(off, dict):
        return off.get(modality)
    return off


class SingleChannelStager:
    """C2 adapter of a one-channel network: ``stage(batch)`` = ``forward(signals[modality], offset_db)[0]``."""

    seq_len = None

    @property
    def n_classes(self) -> int:
        return self.clf.out_features if hasattr(self, "clf") else self.net.n_classes

    @property
    def input_spec(self):
        from physioex.models.protocol import InputSpec

        return InputSpec(channels=(self.modality,), fs={self.modality: FS}, seq_len=self.seq_len,
                         needs_offset_db=True)

    def stage(self, batch) -> torch.Tensor:
        return self(batch["signals"][self.modality], _offset(batch, self.modality))[0]


class MultiChannelStager:
    """C2 adapter of ``MultiChannelNet``: ``stage(batch)`` = fused logits of ``forward(signals, offset_db)``."""

    seq_len = None
    needs_lengths = False

    @property
    def n_classes(self) -> int:
        return self._fused_head().out_features

    def _fused_head(self):
        return self.fused

    @property
    def input_spec(self):
        from physioex.models.protocol import InputSpec

        return InputSpec(channels=tuple(self.mods), fs={m: FS for m in self.mods}, seq_len=self.seq_len,
                         needs_offset_db=True, needs_lengths=self.needs_lengths)

    def _offsets(self, batch):
        offs = {m: _offset(batch, m) for m in self.mods}
        return None if all(v is None for v in offs.values()) else {m: v for m, v in offs.items() if v is not None}

    def stage(self, batch) -> torch.Tensor:
        return self(batch["signals"], self._offsets(batch))[0]


class WholeNightStager(MultiChannelStager):
    """C2 adapter of ``WholeNightNet``: variable-length nights, ``batch["lengths"]`` (B,) optional."""

    needs_lengths = True

    def _fused_head(self):
        return self.mm.fused

    def stage(self, batch) -> torch.Tensor:
        return self(batch["signals"], self._offsets(batch), None, batch.get("lengths"))[0]
