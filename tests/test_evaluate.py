"""physioex_zoo.evaluate: voting protocol and multimodal night preparation (CPU, synthetic)."""

import numpy as np
import pytest
import torch
from sklearn.metrics import cohen_kappa_score

from physioex_zoo.evaluate import MultiNight, metrics, prepare_multinight, voting_eval


class PosModel(torch.nn.Module):
    """Logits from the first sample of each epoch of EEG plus a position-in-window term, so that votes
    differ between offsets; aux heads = fused logits with a modality bias."""

    def __init__(self, mods=("EEG", "EOG", "EMG")):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.mods = list(mods)
        self.disabled = set()
        self.calls = []

    def forward(self, x, offset_db=None, occlude=None):
        self.calls.append((occlude is not None, set(self.disabled)))
        B, L, _ = x["EEG"].shape
        cls = x["EEG"][..., 0].round().long().clamp(0, 4)  # (B, L)
        logits = torch.nn.functional.one_hot(cls, 5).float() * 2.0
        pos = torch.arange(L).float() / L  # (L,)
        logits[..., 4] += pos  # late positions lean to class 4
        logits = logits + self.w
        aux = {m: logits + 0.0 for m in self.mods}
        return logits, aux, {}


def make_night(n, seed=0, ds="d"):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 5, n)
    x = np.zeros((n, 3000), np.float32)
    x[:, 0] = y
    x[rng.random(n) < 0.3, 0] = 4.0  # some errors
    y[rng.random(n) < 0.05] = -1
    xs = {m: x.copy() for m in ("EEG", "EOG", "EMG")}
    return MultiNight(ds, f"s{seed}", xs, y.astype(np.int64), {m: 0.0 for m in xs})


def reference_votes(model, nt, L):
    """Brute force: every window [o + kL, o + (k+1)L) for every offset, one at a time."""
    n = len(nt.y)
    votes, counts = np.zeros((n, 5)), np.zeros(n)
    for o in range(L):
        for s in range(o, n - L + 1, L):
            xb = {
                m: torch.from_numpy(np.asarray(v[s : s + L], np.float32))[None]
                for m, v in nt.x.items()
            }
            lg, _, _ = model(xb, None, None)
            votes[s : s + L] += lg[0].detach().numpy()
            counts[s : s + L] += 1
    return (votes / np.maximum(counts, 1)[:, None]).argmax(-1)


@pytest.mark.parametrize("L,bs", [(20, 64), (21, 3), (7, 1)])
def test_voting_matches_bruteforce(L, bs):
    model = PosModel()
    nights = [make_night(n, seed=k) for k, n in enumerate([L - 1, 3 * L + 5, 101, 250])]
    res = voting_eval(model, nights, L, bs=bs, return_preds=True)
    assert res["nights"] == 3  # the night shorter than L is skipped
    yt_all, yp_all = [], []
    for nt, (yt, yp) in zip(nights[1:], res["preds"]):
        ref = reference_votes(model, nt, L)
        msk = nt.y >= 0
        np.testing.assert_array_equal(yt, nt.y[msk])
        np.testing.assert_array_equal(yp, ref[msk])
        yt_all.append(yt)
        yp_all.append(yp)
    yt, yp = np.concatenate(yt_all), np.concatenate(yp_all)
    assert res["kappa"] == pytest.approx(cohen_kappa_score(yt, yp))
    assert res["n_epochs"] == len(yt)
    assert res["per_dataset"]["d"]["nights"] == 3


def test_voting_occlude_head_disabled_restored():
    model = PosModel()
    nt = make_night(60)
    voting_eval(model, [nt], 20, occlude={"EMG"}, head="EOG", disabled={"F"})
    assert all(occ and dis == {"F"} for occ, dis in model.calls)
    assert model.disabled == set()
    model.calls.clear()
    voting_eval(model, [nt], 20)
    assert not any(occ for occ, _ in model.calls)


def test_voting_no_night_raises():
    with pytest.raises(ValueError):
        voting_eval(PosModel(), [make_night(5)], 20)


def test_metrics_perfect():
    y = np.array([0, 1, 2, 3, 4, 0])
    m = metrics(y, y)
    assert m["kappa"] == 1.0 and m["acc"] == 1.0 and m["macro_f1"] == 1.0
    assert m["n_epochs"] == 6


def test_prepare_multinight_trim_and_mask():
    n = 12
    rng = np.random.default_rng(0)
    xs = {m: rng.standard_normal((n, 3000)).astype(np.float32) for m in ("EEG", "EOG")}
    xs["EEG"][:2] = 0.0  # flat margin in EEG only
    xs["EOG"][-1] = 0.0  # flat margin in EOG only
    xs["EOG"][5] = 0.0  # flat inside: masked, kept
    xs["EEG"][7, :1500] = 0.0  # partly flat: masked
    y = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2])  # one label too many: truncated
    nt, why = prepare_multinight(xs, {"EEG": 100.0, "EOG": 100.0}, y)
    assert why == "ok"
    assert len(nt.y) == n - 3  # epochs 2..10
    np.testing.assert_array_equal(nt.x["EEG"], xs["EEG"][2:11])
    assert nt.y[5 - 2] == -1 and nt.y[7 - 2] == -1
    assert (nt.y >= 0).sum() == n - 3 - 2
    assert nt.offset_db == {"EEG": 0.0, "EOG": 0.0}


def test_prepare_multinight_rejects():
    x = np.zeros((4, 3000), np.float32)
    assert prepare_multinight({"EEG": x}, {"EEG": 100.0}, np.zeros(4))[1] == "all flat"
    assert prepare_multinight({"EEG": x}, {"EEG": 128.0}, np.zeros(4))[1] == "EEG fs 128.0"
