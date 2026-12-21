"""eeg_multi input path on a synthetic profile (duck-typed CacheV2 API).

The real eeg_multi profile is built by physioex later; this fake follows the CacheV2 reader API.
"""

import numpy as np
import pytest
import torch
from physioex.data.cache_v2.api import resample_night

from physioex_zoo.foundation import input as I

N_EP = 50


class FakeEEGMulti:
    """Two nights, 10-20 names, native rates <= 256 Hz, float16 epoched like the reader."""

    # Real eeg_multi name format: <electrode>-<reference>.
    NIGHTS = {
        "s1": {"C3-M2": 256.0, "C4-M1": 256.0, "O1-M2": 128.0},
        "s2": {"F3-M2": 200.0, "C4-M1": 100.0, "Fpz-Cz": 100.0, "C3-CLE": 200.0, "C4-A1": 100.0},
    }

    subjects = list(NIGHTS)

    def channels(self, subject):
        return list(self.NIGHTS[subject])

    def signal(self, subject, ch):
        fs = self.NIGHTS[subject][ch]
        rng = np.random.default_rng(abs(hash((subject, ch))) % 2**32)
        return rng.normal(size=(N_EP, int(30 * fs))).astype(np.float16), fs

    def labels(self, subject):
        return (np.arange(N_EP) % 5).astype(np.int8)


@pytest.mark.parametrize("fs_out", [100.0, 128.0, 200.0, 256.0])
def test_resampled_to_native_fs(fs_out):
    c = FakeEEGMulti()
    x, y, names = I.load_eeg_multi_night(c, "s1", fs_out)
    assert names == ["C3-M2", "C4-M1", "O1-M2"]
    assert x.shape == (N_EP, 3, int(30 * fs_out)) and x.dtype == np.float32
    for k, ch in enumerate(names):
        raw, fs = c.signal("s1", ch)
        np.testing.assert_array_equal(x[:, k], resample_night(raw, fs, fs_out))
    assert y.dtype == np.int64 and len(y) == N_EP


def test_channel_order_and_missing():
    x, _, names = I.load_eeg_multi_night(FakeEEGMulti(), "s2", 200.0, ["C4", "O2", "F3"])
    assert names == ["C4-M1", "F3-M2"] and x.shape[1] == 2
    with pytest.raises(ValueError):
        I.load_eeg_multi_night(FakeEEGMulti(), "s2", 200.0, ["O2"])


def test_night_channels_real_names():
    c = FakeEEGMulti()
    req = ["F3", "F4", "C3", "C4", "O1", "O2", "Fpz"]
    assert I.night_channels(c, "s2", req) == ["F3-M2", "C3-CLE", "C4-M1", "Fpz-Cz"]
    # same electrode with two references: the first in stored order (C4-M1 before C4-A1)
    assert I.night_channels(c, "s2", ["c4"]) == ["C4-M1"]
    # an exact stored name still selects that derivation
    assert I.night_channels(c, "s2", ["C4-A1", "C4"]) == ["C4-A1", "C4-M1"]
    assert I.night_channels(c, "s1", ["F3"]) == []


def test_windows_feed_encoder_shape():
    class Model:
        NATIVE_FS = 200.0

    x, y = I.eeg_multi_windows("fake", "s1", Model(), seq_len=21, cache=FakeEEGMulti())
    assert x.shape == (2, 21, 3, 6000) and y.shape == (2, 21)
    assert x.dtype == torch.float32 and y.dtype == torch.int64


def test_open_uses_eeg_multi_profile(monkeypatch):
    import physioex.data.cache_v2.api as api

    seen = {}
    monkeypatch.setattr(api, "open_cache", lambda d, profile, root=None: seen.update(p=profile))
    I.open_eeg_multi("hmc")
    assert seen["p"] == "eeg_multi"
