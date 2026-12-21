"""BENDR layout mapping on the real eeg_multi derivation names (<electrode>-<reference>)."""

import pytest
import torch

from physioex_zoo.foundation import bendr
from physioex_zoo.foundation.channel_mapping import (
    BENDR_TARGET_CHANNELS,
    _normalize_channel_name,
    map_to_bendr_layout,
)

PSG6 = ["C3-M2", "C4-M1", "F3-M2", "F4-M1", "O1-M2", "O2-M1"]


@pytest.mark.parametrize(
    "name,want",
    [
        ("C4-M1", "C4"),
        ("F3-M2", "F3"),
        ("C3-CLE", "C3"),
        ("O1-AVG", "O1"),
        ("Cz-A1", "CZ"),
        ("T3-M1", "T7"),
        ("C3-A2", "C3"),
        ("Fpz-Cz", "FZ"),  # upstream alias kept
        ("EOG E1-M2", ""),
    ],
)
@pytest.mark.parametrize("fn", [_normalize_channel_name, bendr._normalize_channel_name])
def test_active_electrode(fn, name, want):
    assert fn(name) == want


def test_map_to_bendr_layout_six_channels():
    x = torch.randn(2, 6, 512)
    mapped, active = map_to_bendr_layout(x, PSG6)
    assert len(active) == 6
    assert sorted(BENDR_TARGET_CHANNELS[i] for i in active) == ["C3", "C4", "F3", "F4", "O1", "O2"]
    assert mapped[:, active].abs().sum() > 0


def test_bendr_private_mapper_six_channels():
    mapped, active = bendr._map_to_bendr_layout(torch.randn(2, 6, 512), PSG6)
    assert len(active) == 6 and mapped[:, active].abs().sum() > 0


@pytest.mark.parametrize("mapper", [map_to_bendr_layout, bendr._map_to_bendr_layout])
def test_zero_match_raises(mapper):
    with pytest.raises(ValueError, match="0 channels matched"):
        mapper(torch.randn(1, 2, 256), ["EOG E1-M2", "EMG chin"])
