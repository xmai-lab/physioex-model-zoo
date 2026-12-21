"""Contract tests for the 9 foundation encoders.

Two tiers:
  - **Cheap (default CI)**: class attributes, inheritance, and that each
    model's NATIVE_FS matches its registry input_spec. These
    never touch HuggingFace or heavy deps.
  - **Gated (@network)**: actually build the encoder with random init and check the
    (B,L,C,T)->(B,L,D) contract. Deselected unless PHYSIOEX_TEST_NETWORK=1, since
    building needs braindecode/transformers/checkpoints.
"""

import pytest
import torch

from physioex_zoo.foundation import (
    FoundationEncoder,
    CBraModEncoder,
    BENDREncoder,
    LaBraMEncoder,
    BIOTEncoder,
    SleepFMEncoder,
    TFCEncoder,
    REVEEncoder,
    SJEEncoder,
    NeuroLMEncoder,
)
from physioex_zoo.foundation.registry import FMS, input_spec

VALID_STRATEGIES = {"first", "pad_fixed", "layout", "all"}

ENCODERS = [
    CBraModEncoder,
    BENDREncoder,
    LaBraMEncoder,
    BIOTEncoder,
    SleepFMEncoder,
    TFCEncoder,
    REVEEncoder,
    SJEEncoder,
    NeuroLMEncoder,
]


@pytest.mark.parametrize("cls", ENCODERS, ids=lambda c: c.MODEL_NAME)
def test_encoder_is_foundation_subclass(cls):
    assert issubclass(cls, FoundationEncoder)


@pytest.mark.parametrize("cls", ENCODERS, ids=lambda c: c.MODEL_NAME)
def test_encoder_class_attributes(cls):
    assert isinstance(cls.MODEL_NAME, str) and cls.MODEL_NAME != "foundation"
    assert isinstance(cls.NATIVE_FS, float) and 0 < cls.NATIVE_FS <= 256
    assert cls.CHANNEL_STRATEGY in VALID_STRATEGIES


@pytest.mark.parametrize("cls", ENCODERS, ids=lambda c: c.MODEL_NAME)
def test_encoder_native_fs_matches_input_spec(cls):
    """NATIVE_FS (was PIPELINE_PRESET) is the fs the registry entry declares."""
    name = next(n for n, s in FMS.items() if s.cls == cls.__name__)
    spec = input_spec(name)
    assert set(spec.fs.values()) == {cls.NATIVE_FS}
    assert spec.cache_profile == "eeg_multi"


def test_all_model_names_unique():
    names = [c.MODEL_NAME for c in ENCODERS]
    assert len(names) == len(set(names))


# ── Gated real-build tests ───────────────────────────────────────────


@pytest.mark.network
@pytest.mark.slow
@pytest.mark.parametrize("cls", ENCODERS, ids=lambda c: c.MODEL_NAME)
def test_encoder_encode_shape_random_init(cls):
    """Build with random init (no checkpoint) and check the embedding shape."""
    model = cls(in_chan=2, checkpoint_path=None)
    x = torch.randn(1, 3, 2, 3000)  # (B, L, C, T)
    out = model.encode(x)
    assert out.ndim == 3
    assert out.shape[0] == 1 and out.shape[1] == 3
    assert out.shape[2] == model.embedding_dim


def test_cbramod_returns_encoder_features_not_proj_out():
    """Regression: embeddings must be encoder features, not the proj_out
    (masked-patch reconstruction head) output."""
    pytest.importorskip("braindecode")
    try:
        from braindecode.models import CBraMod
    except Exception as e:  # pragma: no cover - broken optional dep
        pytest.skip(f"braindecode CBraMod unavailable: {e}")

    import physioex_zoo.foundation.cbramod as mod

    torch.manual_seed(0)
    raw = CBraMod(n_chans=1, n_times=6000, sfreq=200, return_encoder_output=True)
    # make proj_out clearly non-identity
    ref_proj = raw.proj_out
    ref_proj.eval()
    ref_enc = raw.encoder

    # build wrapper around random weights (no download)
    orig_build = mod.CBraModEncoder._build_encoder
    mod.CBraModEncoder._build_encoder = lambda self, **kw: raw
    try:
        enc = mod.CBraModEncoder.__new__(mod.CBraModEncoder)
        torch.nn.Module.__init__(enc)
        enc.in_chan = 1
        enc._ckpt_path = None
        enc.encoder = raw
        enc.embedding_dim = enc._get_embedding_dim()
        enc._load_pretrained(None)
        enc._freeze_encoder()
    finally:
        mod.CBraModEncoder._build_encoder = orig_build

    x = torch.randn(2, 3, 1, 6000)
    feats = {}
    hook = ref_enc.register_forward_hook(lambda m, i, o: feats.setdefault("o", o))
    out = enc(x)  # (B, L, 200)
    hook.remove()

    expected = feats["o"]  # last call: (B*L, C, n_patch, 200)
    expected = expected.mean(dim=(1, 2)).reshape(2, 3, -1)
    assert out.shape == (2, 3, 200)
    assert torch.allclose(out, expected, atol=1e-6)
    wrong = ref_proj(feats["o"]).mean(dim=(1, 2)).reshape(2, 3, -1)
    assert not torch.allclose(out, wrong, atol=1e-3)
