"""physioex_zoo.data on a synthetic cache v2 profile written with physioex's own writer."""

import json
import os
import re
import zlib
from pathlib import Path

import numpy as np
import pytest
import torch
from physioex.data.cache_v2 import (
    DatasetPlan,
    SubjectSource,
    make_subject_plan,
    write_dataset,
)

from physioex_zoo import data as zd
from physioex_zoo.pretrained import PINNED

EP = 30.0
N = 200  # recorded epochs per night; the writer keeps epochs 20..179 (60 around sleep)
FIRST, END = 20, N - 20
NIGHTS = {
    "s1": {"EEG": 100.0, "EOG": 100.0, "EMG": 200.0},
    "s2": {"EEG": 100.0, "EMG": 256.0},
}


def _night(sid, ch, fs):
    rng = np.random.default_rng(zlib.crc32(f"{sid}/{ch}".encode()))
    x = rng.normal(size=(N, int(round(EP * fs)))).astype(np.float32)
    s = int(round(fs))
    x[FIRST : FIRST + 3] = 0  # flat start of the stored window: trimmed
    x[END - 2 : END] = 0  # flat end: trimmed
    x[60] = 0  # inner fully flat epoch: kept, masked
    x[70, 5 * s : 6 * s] = 0  # one flat second: partly flat, kept, masked
    return x


def _labels():
    y = np.array([0] * 80 + [2] * (N - 160) + [0] * 80)
    y[90] = -1  # unscored: kept, masked
    return y


class Source(SubjectSource):
    def channel_fs(self, sid):
        return dict(NIGHTS[sid])

    def signals(self, sid):
        return {ch: (_night(sid, ch, fs), fs) for ch, fs in NIGHTS[sid].items()}

    def events(self, sid):
        return []

    def events_source(self, sid):
        return False

    def subject_info(self, sid):
        return {"clean_level": "rich"}


@pytest.fixture(scope="module")
def v2root(tmp_path_factory):
    root = tmp_path_factory.mktemp("v2")
    subs = [
        make_subject_plan(
            sid,
            _labels(),
            (80 * EP - 1800, (N - 80) * EP + 1800),
            N,
            chans,
            header={"duration_sec": N * EP},
        )
        for sid, chans in NIGHTS.items()
    ]
    splits = {"0": {"train": ["s1"], "valid": [], "test": ["s2"]}}
    prov = {"epoch_sec": EP, "dtype": "float16", "labels_revision": 1, "source": "built"}
    write_dataset(DatasetPlan("fake", "clean", subs, splits, 1, prov), root, Source(), n_workers=1)
    return root


def _expected_y():
    y = _labels()[FIRST:END].astype(np.int64)
    y[[60 - FIRST, 70 - FIRST, 90 - FIRST]] = -1
    return y[3:-2]


def test_eeg_trim_and_masks(v2root):
    nt, why = zd.load_night("fake", "s1", "EEG", root=v2root)
    assert why == "ok" and nt.fs == 100.0 and nt.offset_db == 0.0
    assert nt.x.shape == (END - FIRST - 5, 3000) and nt.x.dtype == np.float16
    np.testing.assert_array_equal(nt.y, _expected_y())
    assert nt.y.dtype == np.int64
    want = _night("s1", "EEG", 100.0)[FIRST + 3 : END - 2].astype(np.float16)
    np.testing.assert_array_equal(nt.x.view(np.uint16), want.view(np.uint16))


@pytest.mark.parametrize("sid,fs", [("s1", 200.0), ("s2", 256.0)])
def test_emg_resampled_with_offset(v2root, sid, fs):
    nt, why = zd.load_night("fake", sid, "EMG", root=v2root)
    assert why == "ok" and nt.fs == fs
    assert nt.x.shape == (END - FIRST - 5, 3000) and nt.x.dtype == np.float16
    stored = _night(sid, "EMG", fs)[FIRST + 3 : END - 2].astype(np.float16)
    np.testing.assert_array_equal(nt.x, zd.to_100hz(stored, fs).astype(np.float16))
    assert nt.offset_db == pytest.approx(10 * np.log10((min(100.0, fs / 2) - 10.0) / 40.0))
    np.testing.assert_array_equal(nt.y, _expected_y())


def test_offset_formula():
    assert zd.emg_offset_db(200.0) == pytest.approx(10 * np.log10(90 / 40))
    assert zd.emg_offset_db(256.0) == pytest.approx(10 * np.log10(90 / 40))
    assert zd.emg_offset_db(100.0) == pytest.approx(10 * np.log10(40 / 40))
    assert zd.emg_offset_db(128.0) == pytest.approx(10 * np.log10(54 / 40))


def test_flat_epochs():
    x = np.ones((3, 300), np.float32) * np.arange(300)
    x[0] = 0
    x[1, 100:200] = 5
    full, part = zd.flat_epochs(x, 100.0)
    assert full.tolist() == [True, False, False] and part.tolist() == [False, True, False]


def test_missing_channel_and_load_nights(v2root):
    nt, why = zd.load_night("fake", "s2", "EOG", root=v2root)
    assert nt is None and why.startswith("cache")
    nights, skipped = zd.load_nights("fake", "EOG", root=v2root)
    assert [n.subject for n in nights] == ["s1"] and skipped == {"cache": 1}


def test_all_flat_and_wrong_fs():
    y = np.zeros(4, np.int64)
    assert zd.prepare_night(np.zeros((4, 3000)), y, 100.0, "EEG") == (None, "all flat")
    x = np.random.default_rng(0).normal(size=(4, 3840))
    assert zd.prepare_night(x, y, 128.0, "EEG") == (None, "fs 128.0")
    assert zd.prepare_night(x, -np.ones(4), 128.0, "EMG") == (None, "no scored epoch")


def _toy(n, masked=()):
    y = np.arange(n, dtype=np.int64) % 5
    y[list(masked)] = -1
    x = (np.arange(n * 3000, dtype=np.float32) % 1000).reshape(n, 3000).astype(np.float16)
    return zd.Night("d", "s", x, y, 1.5, 100.0)


def test_sequence_dataset_windows():
    ds = zd.SequenceDataset([_toy(50, masked=range(0, 21)), _toy(10)], seq_len=21)
    assert ds.windows == [(0, 21), (0, 29)]  # all-masked window and short night dropped
    x, y, off = ds[1]
    assert x.shape == (21, 3000) and x.dtype == torch.float32 and y.dtype == torch.int64
    assert torch.equal(y, torch.from_numpy(ds.nights[0].y[29:50])) and float(off) == 1.5
    tr = zd.SequenceDataset([_toy(50)], seq_len=21, stride=10)
    assert [s for _, s in tr.windows] == [0, 10, 20, 29]


def test_random_offset_sequences_cover_every_epoch():
    nights = [_toy(53), _toy(41)]
    ds = zd.RandomOffsetSequences(nights, seq_len=20, max_shift=300, seed=3)
    for k in range(4):
        ds.set_epoch(k)
        for i, nt in enumerate(nights):
            seen = np.zeros(len(nt.y), int)
            for j, s in ds.windows:
                if j == i:
                    seen[s : s + 20] += 1
            assert seen.min() >= 1 and seen.max() <= 2
    ds.set_epoch(0)
    w0 = list(ds.windows)
    ds.set_epoch(0)
    assert ds.windows == w0
    x, y, off = ds[len(ds) - 1]
    assert x.shape == (20, 3000) and y.shape == (20,)
    nshift = zd.RandomOffsetSequences(nights, seq_len=20, max_shift=0)
    i, s = nshift.windows[0]
    assert torch.equal(nshift[0][0], torch.from_numpy(nights[i].x[s : s + 20].astype(np.float32)))


def test_night_dataset_and_collate():
    ds = zd.NightDataset([_toy(30), _toy(12), _toy(5, masked=range(5))])
    assert len(ds) == 2 and ds.lengths == [30, 12]
    b = zd.collate_nights([ds[0], ds[1]])
    assert b["x"].shape == (2, 30, 3000) and b["lengths"].tolist() == [30, 12]
    assert (b["y"][1, 12:] == -1).all() and (b["x"][1, 12:] == 0).all()
    assert b["off"].tolist() == [1.5, 1.5]
    assert zd.NightDataset([_toy(30)], max_len=12).lengths == [12, 12, 6]


ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]*$")

# sha256 of the split files uploaded to the HF repo at pretrained.PINNED.
SPLIT_SHA256 = {
    "mass_fold0": "a08b84322785850c7ef0550793e13c25fa4503b4c10bb387eb98100d3cef38a8",
    "shhs1": "e78df733b8347b3460f8183b449d4ef2a552f948545b601b26fb8018ac0b693a",
}
FAKE_SPLIT = {"fake_ds": {"train": ["a1", "a2"], "valid": ["b1"], "test": ["c1"]}}


def _check_split(sp):
    assert sp and all(isinstance(ds, str) for ds in sp)
    for parts in sp.values():
        assert set(parts) == {"train", "valid", "test"}
        sets = [set(parts[k]) for k in ("train", "valid", "test")]
        for k in ("train", "valid", "test"):
            assert all(isinstance(s, str) and ID.match(s) for s in parts[k])
            assert len(set(parts[k])) == len(parts[k])
        assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])


def test_split_names():
    assert zd.split_names() == ["mass_fold0", "shhs1"]


def test_load_split_downloads_pinned(monkeypatch, tmp_path):
    import huggingface_hub

    calls = []

    def fake_download(repo_id, filename, revision=None, **kw):
        calls.append((repo_id, filename, revision))
        f = tmp_path / filename.replace("/", "_")
        f.write_text(json.dumps(FAKE_SPLIT))
        return str(f)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    sp = zd.load_split("mass_fold0")
    _check_split(sp)
    assert sp == FAKE_SPLIT
    assert calls == [("xmai-lab/physioex-zoo", "splits/mass_fold0.json", PINNED)]
    zd.load_split("shhs1", revision="abc")
    assert calls[-1][1:] == ("splits/shhs1.json", "abc")


def test_load_split_local_path(tmp_path, monkeypatch):
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: pytest.fail("download"))
    (tmp_path / "mine.json").write_text(json.dumps(FAKE_SPLIT))
    assert zd.load_split("mine", path=tmp_path) == FAKE_SPLIT
    assert zd.load_split("x", path=tmp_path / "mine.json") == FAKE_SPLIT


def test_no_split_files_in_package():
    import physioex_zoo

    pkg = Path(physioex_zoo.__file__).parent
    assert not (pkg / "splits").exists()


@pytest.mark.network
@pytest.mark.skipif(
    not os.environ.get("ZOO_NETWORK_TESTS"),
    reason="real HF download: set ZOO_NETWORK_TESTS=1",
)
@pytest.mark.parametrize("name", ["mass_fold0", "shhs1"])
def test_split_content_on_hf(name):
    import hashlib

    from huggingface_hub import hf_hub_download

    f = hf_hub_download("xmai-lab/physioex-zoo", f"splits/{name}.json", revision=PINNED)
    assert hashlib.sha256(Path(f).read_bytes()).hexdigest() == SPLIT_SHA256[name]
    sp = zd.load_split(name)
    _check_split(sp)
    if name == "mass_fold0":
        assert sorted(sp) == [f"mass_ss0{i}" for i in range(1, 6)]
    else:
        assert list(sp) == ["shhs_visit1"]


def test_unknown_split():
    with pytest.raises(KeyError):
        zd.load_split("nope")
