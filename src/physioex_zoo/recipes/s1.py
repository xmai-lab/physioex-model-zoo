"""Stage S1: one single-channel branch (``ZooChannel``) trained alone.

Port of ``train_channelnet.py`` (physioex-channelnet ``39-zoo``, 5e2f1c2). Batches are the
``(x (B, L, 3000), y (B, L), offset_db (B,))`` tuples of :class:`physioex_zoo.data.SequenceDataset`
or :class:`~physioex_zoo.data.RandomOffsetSequences` with the default collate.

Protocol values (``PROTOCOLS``) map to ``Trainer.fit`` arguments: ``lr``, ``weight_decay``
(``wd``), ``adam_eps`` (``eps``), ``lr_schedule`` (``const`` / ``cosine`` over the step budget),
``max_steps`` / ``max_epochs``, ``val_every``, ``select``, ``patience`` and ``min_vals``. The
``proof`` protocol (AdamW, class-weighted CE, LSTM-input weight decay x10) is
``S1Recipe(class_weights=w, lstm_input_wd=10 * wd)`` with an AdamW optimizer built from
``param_groups`` (see :func:`physioex_zoo.cli`).
"""

from __future__ import annotations

from typing import Any

import torch

from physioex_zoo.recipes.common import ce, flat_ce

_REG = dict(
    seq_len=20, stride=1, batch=32, lr=1e-4, wd=1e-4, optim="adam", weighted=False, dropout=0.1
)
PROTOCOLS: dict[str, dict[str, Any]] = {
    "proof": dict(
        seq_len=21,
        stride=10,
        batch=32,
        lr=1e-3,
        wd=1e-4,
        optim="adamw",
        weighted=True,
        max_passes=100,
        select="kappa",
    ),
    "phan": dict(
        seq_len=20,
        stride=1,
        batch=32,
        lr=1e-4,
        wd=0.0,
        optim="adam",
        weighted=False,
        max_passes=10,
        select="loss",
        val_ratio=0.1,
        patience=10,
        patience_unit="pass",
    ),
    "reg1": dict(
        _REG, max_passes=10, select="loss", val_ratio=0.1, patience=10, patience_unit="pass"
    ),
    "reg12": dict(_REG, sampler="random", max_shift=300, steps=48760, val_every=487, select="loss"),
    "reg123": dict(
        _REG,
        sampler="random",
        max_shift=300,
        steps=48760,
        val_every=487,
        select="kappa",
        sched="cosine",
        patience=20,
        patience_unit="val",
    ),
    "st-phan": dict(
        seq_len=21,
        stride=1,
        batch=32,
        lr=1e-4,
        wd=0.0,
        eps=1e-7,
        optim="adam",
        weighted=False,
        dropout=0.1,
        max_passes=1000,
        val_every=100,
        select="loss",
        patience=200,
        patience_unit="val",
        min_vals=5000,
    ),
}


class S1Recipe:
    """Single-channel branch: ``model(x, offset_db) -> (logits, out)``, CE on the logits."""

    def __init__(
        self,
        class_weights: torch.Tensor | None = None,
        lstm_input_wd: float | None = None,
        wd: float = 0.0,
    ):
        self.class_weights = class_weights
        self.lstm_input_wd, self.wd = lstm_input_wd, wd
        self.loss_fn = ce(class_weights)

    def forward(self, model, batch, variant=None):
        x, _, off = batch
        logits, _ = model(x, off)
        return logits

    def loss(self, outputs, batch):
        if self.loss_fn.weight is not None and self.loss_fn.weight.device != outputs.device:
            self.loss_fn = ce(self.class_weights.to(outputs.device))
        return flat_ce(self.loss_fn, outputs, batch[1])

    def predictions(self, outputs, batch, variant=None):
        return outputs, batch[1]

    def param_groups(self, model):
        if self.lstm_input_wd is None:
            return None  # all parameters, one group (Adam of the phan/reg protocols)
        first = "epoch_rnn.rnns.0.weight_ih"
        lstm1 = [p for n, p in model.named_parameters() if n.startswith(first)]
        rest = [p for n, p in model.named_parameters() if not n.startswith(first)]
        return [
            {"params": lstm1, "weight_decay": self.lstm_input_wd},
            {"params": rest, "weight_decay": self.wd},
        ]

    def on_batch(self, batch, step):
        return batch

    def eval_variants(self):
        return {}
