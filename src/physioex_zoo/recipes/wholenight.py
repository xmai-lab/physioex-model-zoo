"""Whole-night sequence level on top of a trained S3 model (:class:`physioex_zoo.fusion.WholeNightNet`).

Port of ``train_wholenight.py`` (physioex-channelnet ``39-zoo``, 5e2f1c2). Batches are padded
nights (:func:`physioex_zoo.recipes.data.collate_mm_nights`)::

    {"x": {m: (B, T, 3000)}, "offset_db": {m: (B,)}, "labels": (B, T) -1-padded, "lengths": (B,)}

The training budget is in labelled epochs (``progress`` = labelled epochs of the batch), the
schedule is a warmup + cosine on the fraction of the budget seen
(:func:`~physioex_zoo.recipes.common.warmup_cosine_fraction`), validation happens at ``n_vals``
evenly spaced thresholds (``val_every`` as a list), the loss is the deep-supervised sum over the
loops, non-finite losses stop the run (``nonfinite="raise"``). Three learning-rate groups:
sequence stacks, heads, residual gains.
"""

from __future__ import annotations

from collections.abc import Sequence

from physioex_zoo.fusion import MODALITIES, occlusion_probs, sample_occlusion
from physioex_zoo.recipes.common import ce, flat_ce


class WholeNightRecipe:
    def __init__(
        self,
        mods: Sequence[str] = MODALITIES,
        kappa: dict[str, float] | None = None,
        occlusion: bool = True,
        occ_scale: float = 0.5,
        aux: float = 0.3,
        deep_sup: float = 0.0,
        packed: bool = True,
        lr_seq: float = 1e-5,
        lr_head: float = 1e-4,
        lr_gain: float | None = None,
    ):
        self.mods = list(mods)
        self.probs = occlusion_probs(kappa, occ_scale) if occlusion and kappa else None
        self.aux, self.deep_sup, self.packed = aux, deep_sup, packed
        self.lr_seq, self.lr_head, self.lr_gain = lr_seq, lr_head, lr_gain
        self.loss_fn = ce()

    def forward(self, model, batch, variant=None):
        lengths = batch.get("lengths") if self.packed else None
        return model(batch["x"], batch.get("offset_db"), batch.get("occlude"), lengths=lengths)

    def _loop_loss(self, lg, aux, y):
        ls = flat_ce(self.loss_fn, lg, y)
        return ls + self.aux * sum(flat_ce(self.loss_fn, aux[m], y) for m in self.mods)

    def loss(self, outputs, batch):
        y = batch["labels"]
        losses = [self._loop_loss(lg, aux, y) for lg, aux in outputs[2]["loops"]]
        if self.deep_sup and len(losses) > 1:
            return losses[-1] + self.deep_sup * sum(losses[:-1]) / (len(losses) - 1)
        return losses[-1]

    def predictions(self, outputs, batch, variant=None):
        return outputs[0], batch["labels"]

    def param_groups(self, model):
        lrs = (
            (model.seq_parameters(), self.lr_seq),
            (model.head_parameters(), self.lr_head),
            (model.gain_parameters(), self.lr_gain or self.lr_head),
        )
        return [{"params": ps, "lr": lr} for ps, lr in lrs if ps]

    def on_batch(self, batch, step):
        if self.probs is not None:
            y = batch["labels"]
            batch = dict(
                batch, occlude=sample_occlusion(y.shape[0], self.probs, self.mods, y.device)
            )
        return batch

    def progress(self, batch) -> int:
        return int((batch["labels"] >= 0).sum())

    def eval_variants(self):
        return {}
