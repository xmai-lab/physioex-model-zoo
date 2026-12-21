"""fm/<name> entries: pinned sources, licences, eeg_multi input specs, no 2.2-removed imports."""

import ast
import re
from pathlib import Path

import pytest

from physioex_zoo.foundation import registry as R
from physioex_zoo.foundation.checkpoints import CHECKPOINT_REGISTRY, REVE_POSITIONS_SOURCE

ROOT = Path(__file__).parents[2]
SHA = re.compile(r"^[0-9a-f]{40}$")
FM_NAMES = ["cbramod", "bendr", "labram", "biot", "sleepfm", "tfc", "reve", "sjepa", "neurolm"]


def test_nine_entries_named_fm():
    e = R.entries()
    assert sorted(e) == sorted("fm/" + n for n in FM_NAMES)
    for k, v in e.items():
        assert v.name == k


@pytest.mark.parametrize("name", FM_NAMES)
def test_source_pinned(name):
    src = CHECKPOINT_REGISTRY[name]
    assert SHA.match(src.revision) or SHA.match(src.sha256 or "x"), name
    s = R.source_string(name)
    if src.source_type == "raw_url":
        assert all(src.revision in u for u in src.raw_urls)
    else:
        assert s.endswith("@" + src.revision)
    assert SHA.match(REVE_POSITIONS_SOURCE.revision)


@pytest.mark.parametrize("name", FM_NAMES)
def test_entry_license_and_spec(name):
    e = R.entries()["fm/" + name]
    assert e.license and e.license != "unknown"
    spec = e.input_spec
    assert spec.cache_profile == "eeg_multi"
    assert spec.channels == R.EEG_1020
    assert set(spec.fs.values()) == {R.encoder_class(name).NATIVE_FS}


def test_from_pretrained_prints_licence(monkeypatch, capsys, caplog):
    class Fake:
        NATIVE_FS = 200.0

        def __init__(self, in_chan, **kw):
            self.kw = kw

        def to(self, device):
            return self

    monkeypatch.setattr(R, "encoder_class", lambda name: Fake)
    with caplog.at_level("INFO", logger="physioex_zoo.foundation"):
        m = R.from_pretrained("labram", in_chan=2)
    out = capsys.readouterr().out
    assert "original licence: MIT" in out and "c431221" in out
    assert "original licence: MIT" in caplog.text
    assert m.kw["channel_names"] == ["F3", "F4"]


ALLOWED = ("physioex.models.protocol", "physioex.models.registry", "physioex.data.cache_v2")


def _physioex_imports(path):
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module:
            yield node.module
        elif isinstance(node, ast.Import):
            yield from (a.name for a in node.names)


def test_no_imports_physioex_22_removes():
    """Only the physioex 2.2 contracts and the cache v2 API: nothing that leaves physioex."""
    files = [
        *(ROOT / "src/physioex_zoo/foundation").glob("*.py"),
        *Path(__file__).parent.glob("*.py"),
    ]
    bad = [
        (f.name, m)
        for f in files
        for m in _physioex_imports(f)
        if (m == "physioex" or m.startswith("physioex.")) and not m.startswith(ALLOWED)
    ]
    assert not bad, bad


def test_no_dataset_registry_in_zoo():
    assert not (ROOT / "src/physioex_zoo/foundation/datasets.py").exists()


@pytest.mark.network
@pytest.mark.parametrize("name", FM_NAMES)
def test_load_pinned_weights(name):
    m = R.from_pretrained(name, in_chan=2)
    assert m.embedding_dim > 0
