"""Pretrained loader (physioex_zoo.pretrained) and the shipped ModelConfig files."""

import json
import os
from importlib import resources

import pytest
import torch

from physioex_zoo import pretrained, registry

MEMBER = "mass/lstm-gru-s42"
NAME = "mass/lstm-gru"


def _cfg_files():
    root = resources.files(registry).joinpath("configs")
    return [
        f for d in root.iterdir() if d.is_dir() for f in d.iterdir() if f.name.endswith(".json")
    ]


def _random_state(stage):
    torch.manual_seed(1)
    model = registry.build(MEMBER, stage=stage)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.01)
    return model.state_dict()


@pytest.fixture
def fake_hub(monkeypatch, tmp_path):
    """Monkeypatched hf_hub_download serving a tiny fake checkpoint per stage."""
    import huggingface_hub

    calls = []
    states = {}

    def fake(repo_id, filename, revision=None, **kw):
        calls.append({"repo_id": repo_id, "filename": filename, "revision": revision})
        stage = filename.split("/")[-2]
        states[stage] = _random_state(stage)
        path = tmp_path / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(states[stage], path)
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake)
    return calls, states


def _same(model, state):
    got = model.state_dict()
    assert got.keys() == state.keys()
    for k, v in state.items():
        assert torch.equal(got[k], v), k


# --- shipped configs ---------------------------------------------------------------------------


def test_one_config_per_member():
    files = _cfg_files()
    assert len(files) == len(registry.members())
    for member in registry.members():
        assert resources.files(registry).joinpath(pretrained.config_path(member)).is_file()


def test_configs_valid_and_public():
    from physioex.models.checkpoint import ModelConfig

    for f in _cfg_files():
        text = f.read_text()
        assert "/sofia" not in text and "/dodrio" not in text and '"/' not in text, f.name
        cfg = ModelConfig.from_json(text)
        member = cfg.extra["member"]
        assert cfg.model_class == "physioex_zoo.registry:make_model"
        assert cfg.model_kwargs == registry.model_kwargs(member)
        assert cfg.input_spec == registry.input_spec(member)
        assert set(cfg.cache_spec) == set(cfg.input_spec.channels) == {"EEG", "EOG", "EMG"}
        assert all(v.startswith("cs1:") for v in cfg.cache_spec.values())
        assert cfg.physioex_min == "2.2.0"
        assert cfg.hf_revision == pretrained.PINNED
        assert cfg.extra["run"]["pipe"] == "702cb90947921189"


def test_config_build_loads_strict():
    cfg = pretrained.load_config(MEMBER)
    model = cfg.build()
    model.load_state_dict(_random_state("S3_F"), strict=True)
    assert type(model).__name__ == "MultiChannelNet"


def test_branch_config():
    cfg = pretrained.load_config(NAME, "EOG")
    assert cfg.input_spec.channels == ("EOG",)
    assert set(cfg.cache_spec) == {"EOG"}
    assert type(cfg.build()).__name__ == "ZooChannel"
    with pytest.raises(ValueError):
        pretrained.load_config(NAME, "S1")


# --- loader ------------------------------------------------------------------------------------


@pytest.mark.parametrize("stage", ["S3_F", "S2_F", "EEG", "EMG"])
def test_from_pretrained_fake(fake_hub, stage):
    calls, states = fake_hub
    model = pretrained.from_pretrained("zoo/" + NAME, stage=stage)
    assert not model.training
    assert calls == [
        {
            "repo_id": "xmai-lab/physioex-zoo",
            "filename": f"{MEMBER}/{stage}/best.pt",
            "revision": pretrained.PINNED,
        }
    ]
    _same(model, states[stage])
    expect = "ZooChannel" if stage in ("EEG", "EMG") else "MultiChannelNet"
    assert type(model).__name__ == expect


def test_revision_passthrough(fake_hub):
    calls, _ = fake_hub
    pretrained.from_pretrained(NAME, revision="abc123")
    assert calls[0]["revision"] == "abc123"


def test_cache_compat(fake_hub):
    from physioex.models.checkpoint import CacheCompatError, CacheNotIndexedError

    calls, _ = fake_hub
    cfg = pretrained.load_config(MEMBER)
    good = {"dataset": "hmc", "provenance": {"channel_spec": dict(cfg.cache_spec, ECG="cs1:x")}}
    pretrained.from_pretrained(NAME, cache=good)
    assert len(calls) == 1

    bad = {"dataset": "hmc", "provenance": {"channel_spec": dict(cfg.cache_spec, EOG="cs1:0")}}
    with pytest.raises(CacheCompatError, match="EOG"):
        pretrained.from_pretrained(NAME, cache=bad)
    with pytest.raises(CacheNotIndexedError):
        pretrained.from_pretrained(NAME, cache={"dataset": "hmc", "provenance": {}})
    assert len(calls) == 1  # the check runs before any download

    # a branch model only checks its own channel
    eeg_only = {"dataset": "hmc", "provenance": {"channel_spec": {"EEG": cfg.cache_spec["EEG"]}}}
    pretrained.from_pretrained(NAME, stage="EEG", cache=eeg_only)


def test_physioex_load_from_pretrained(fake_hub):
    from physioex.models import load_from_pretrained
    from physioex.models.registry import refresh

    calls, states = fake_hub
    refresh()
    model = load_from_pretrained("zoo/" + NAME)
    assert type(model).__name__ == "MultiChannelNet" and not model.training
    assert calls[0]["filename"] == f"{MEMBER}/S3_F/best.pt"
    _same(model, states["S3_F"])


def test_member_entries_mit():
    from physioex.models.pretrained import _license_is_restrictive

    members = {k: e for k, e in registry.entries().items() if not k.startswith("fm/")}
    assert len(members) == len(registry.members()) == 44
    assert {e.license for e in members.values()} == {"MIT"}
    assert not _license_is_restrictive("MIT")


def test_load_does_not_warn_on_licence(fake_hub, caplog):
    import logging

    from physioex.models import load_from_pretrained
    from physioex.models.registry import refresh

    refresh()
    with caplog.at_level(logging.WARNING):
        load_from_pretrained("zoo/" + NAME)
    assert not [r for r in caplog.records if "weights under" in r.getMessage()]


# --- real download (network; anonymous once the repo is public) ------------------------------


@pytest.mark.network
@pytest.mark.skipif(
    os.environ.get("CI") == "true" or not os.environ.get("ZOO_NETWORK_TESTS"),
    reason="real HF download: set ZOO_NETWORK_TESTS=1 (skipped in CI)",
)
def test_real_download_cpu():
    from physioex.models import load_from_pretrained
    from physioex.models.registry import refresh

    refresh()
    model = load_from_pretrained("zoo/" + NAME)
    assert type(model).__name__ == "MultiChannelNet" and not model.training
    x = {m: torch.zeros(1, 20, 3000) for m in ("EEG", "EOG", "EMG")}
    with torch.no_grad():
        logits = model(x)[0]
    assert logits.shape == (1, 20, 5) and torch.isfinite(logits).all()
    eeg = pretrained.from_pretrained(NAME, stage="EEG")
    assert json.loads(json.dumps(pretrained.config_dict(NAME)))["hf_revision"] == pretrained.PINNED
    assert type(eeg).__name__ == "ZooChannel"
