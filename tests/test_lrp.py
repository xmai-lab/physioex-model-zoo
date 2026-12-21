"""LRP entry point and an end-to-end attribution / embedding run on one member (S3_F), synthetic batch."""

from __future__ import annotations

from importlib.metadata import entry_points

import numpy as np
import pytest
import torch

pytest.importorskip("physioex.explain.lrp")
pytest.importorskip("zennit")

from physioex_zoo.lrp import StackedView, register  # noqa: E402
from physioex_zoo.registry import build  # noqa: E402

MEMBER = "mass/lstm-gru-s42"


def _view():
    torch.manual_seed(0)
    return StackedView(build(MEMBER, "S3_F").eval())


def test_entry_point_and_register():
    eps = [
        ep
        for ep in entry_points(group="physioex.lrp_adapters")
        if ep.value == "physioex_zoo.lrp:register"
    ]
    assert eps, "physioex.lrp_adapters entry point missing"
    register()
    from physioex.explain.lrp.model import _adapter_for

    from physioex_zoo.layers import AttentionLayer

    mod = next(m for m in _view().modules() if isinstance(m, AttentionLayer))
    assert _adapter_for(mod) is not None


def test_lrp_attribution_end_to_end():
    from physioex.explain.lrp import ModelLRP, check_conservation

    view = _view()
    x = torch.randn(2, 4, 3, 3000)
    with torch.no_grad():
        logits = view(x)
    assert logits.shape == (2, 4, 5)
    explainer = ModelLRP(view, in_index=1, out_index=2)
    rel, report = explainer(x, return_report=True)
    assert rel.shape == x.shape
    assert torch.isfinite(rel).all() and torch.isfinite(report.relevance_sum).all()
    rep2 = check_conservation(explainer, x)
    assert torch.allclose(rep2.relevance_sum, report.relevance_sum, rtol=1e-4, atol=1e-5)
    assert torch.allclose(report.target, logits[:, 1, 2], rtol=1e-4, atol=1e-5)
    assert (report.ratio.abs() < 10).all()  # bounded: no gradient-like blow-up


def test_extract_embeddings(tmp_path):
    from physioex.models.embed import extract_embeddings

    view = _view()

    class Spec:
        def __init__(self, s):
            self.subject_id = s

    class Synthetic:
        _subjects = [Spec("a"), Spec("b")]
        _n_epochs = {"a": 25, "b": 22}

        def get_subjects(self):
            return [s.subject_id for s in self._subjects]

        def _build_item(self, spec, start, n):
            g = torch.Generator().manual_seed(len(spec.subject_id) + n)
            return {
                "signals": {m: torch.randn(n, 3000, generator=g) for m in ("EEG", "EOG", "EMG")},
                "channel_order": ["EEG", "EOG", "EMG"],
                "labels": torch.randint(0, 5, (n,)),
            }

    out = extract_embeddings(
        view, Synthetic(), "zoo-test", "synthetic", L=20, cache_dir=str(tmp_path)
    )
    e = np.load(out / "a" / "embeddings.npy")
    assert e.shape == (25, 3 * view.model.branches["EEG"].dim) and np.isfinite(e).all()
