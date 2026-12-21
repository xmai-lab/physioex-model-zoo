"""The zoo builds the same models as the source code (physioex 5e2f1c2).

Same parameter names and shapes (a source state_dict loads with strict=True), same count, same init
and same forward (fingerprints written by scripts/make_param_reference.py from the source commit).
"""

import json
from pathlib import Path

import pytest
import torch

from physioex_zoo import registry

REF = json.loads((Path(__file__).parent / "data" / "param_reference.json").read_text())


def test_reference_covers_registry():
    assert set(REF["members"]) == set(registry.members())


@pytest.mark.parametrize("name", sorted(REF["members"]))
def test_member_matches_source(name):
    ref = REF["members"][name]
    torch.manual_seed(0)
    model = registry.build(name)
    sd = model.state_dict()
    assert sorted([k, list(v.shape)] for k, v in sd.items()) == REF["architectures"][ref["arch"]]
    assert sum(p.numel() for p in model.parameters()) == ref["n_params"]
    model.load_state_dict({k: torch.zeros_like(v) for k, v in sd.items()}, strict=True)


@pytest.mark.parametrize("name", sorted(REF["members"]))
def test_member_init_and_forward_match_source(name):
    ref = REF["members"][name]
    torch.manual_seed(0)
    model = registry.build(name)
    psum = float(sum(p.detach().double().sum() for p in model.parameters()))
    torch.manual_seed(1)
    x = {m: torch.randn(1, REF["fingerprint_seq_len"], 3000) for m in model.mods}
    with torch.no_grad():
        lsum = float(model.eval()(x)[0].double().sum())
    assert psum == pytest.approx(ref["param_sum_seed0"], rel=1e-6, abs=1e-6)
    assert lsum == pytest.approx(ref["logits_sum_seed1"], rel=1e-4, abs=1e-4)
