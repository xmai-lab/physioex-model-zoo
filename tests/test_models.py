# ruff: noqa
# fmt: off
"""Ported zoo models: the source unit tests (physioex 5e2f1c2, tests/models/test_zoo_channel.py; the trainer round
trip is dropped, the trainer is not part of the zoo), plus the C2 contract (stage, input_spec) and the registry."""

import pytest
import torch

from physioex.models.protocol import InputSpec, SleepStager

from physioex_zoo import registry
from physioex_zoo.blocks import RAW_K, RAW_ZMAX, MambaMixer, S4DKernel, mlstm_parallel, mlstm_recurrent, raw_scale
from physioex_zoo.channel import EPOCH_ENCODERS, SEQ_ENCODERS, ChannelNet, SleepTransformerChannel, ZooChannel
from physioex_zoo.fusion import MultiChannelNet, WholeNightNet

B, L = 2, 3
PAIRS = [(e, "gru") for e in EPOCH_ENCODERS] + [("lstm", s) for s in SEQ_ENCODERS if s != "gru"] + [
    ("tf", "tf"), ("s4d", "s4d"), ("mamba", "mamba"), ("mlstm", "mlstm"), ("rawcnn", "tcn")]


def _x(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, L, 3000, generator=g), torch.tensor([0.0, 3.0])


@pytest.mark.parametrize("epoch,seq", PAIRS)
def test_shapes_and_layernorm_outputs(epoch, seq):
    torch.manual_seed(0)
    m = ZooChannel("EMG", epoch, seq).eval()
    x, off = _x()
    logits, out = m(x, off)
    assert logits.shape == (B, L, 5) and torch.isfinite(logits).all()
    assert m.dim == 128 and m.n_epoch_blocks == 4 and m.n_seq_blocks == 4
    for i in range(1, 5):
        h, q = out[f"L{i}"], out[f"G{i}"]
        assert h.shape == (B * L, 29, 128) and q.shape == (B, L, 128)
        for t in (h, q):                                   # LayerNorm-ended: zero mean, unit var per token
            assert t.mean(-1).abs().max() < 1e-4
    assert out["e"].shape == (B, L, 128) and out["alpha"].shape == (B, L, 29)
    logits.sum().backward()


def test_z0_has_channelnet_structure():
    z, c = ZooChannel("EEG", "lstm", "gru"), ChannelNet("EEG")
    assert sum(p.numel() for p in z.parameters()) == sum(p.numel() for p in c.parameters())
    # copy ChannelNet weights into Z0 and check the forward is the same
    zs = z.state_dict()
    new = {}
    for k in zs:
        if k.startswith("epoch_blocks."):
            i, rest = k.split(".")[1], ".".join(k.split(".")[2:])
            new[k] = c.state_dict()[f"epoch_rnn.{'rnns' if rest.startswith('rnn') else 'norms'}.{i}." +
                                    rest.split(".", 1)[1]]
        elif k.startswith("seq_blocks."):
            i, rest = k.split(".")[1], ".".join(k.split(".")[2:])
            new[k] = c.state_dict()[f"seq_rnn.{'rnns' if rest.startswith('rnn') else 'norms'}.{i}." +
                                    rest.split(".", 1)[1]]
        else:
            new[k] = c.state_dict()[k]
    z.load_state_dict(new)
    x, off = _x()
    torch.testing.assert_close(z.eval()(x, off)[0], c.eval()(x, off)[0])


@pytest.mark.parametrize("epoch,seq", [("lstm", "gru"), ("rawcnn", "tcn"), ("mamba", "mlstm"), ("patch", "slstm"),
                                       ("s4d", "tf")])
def test_multichannel_gates_zero_equal_branches(epoch, seq):
    torch.manual_seed(0)
    br = {m: ZooChannel(m, epoch, seq).eval() for m in ("EEG", "EOG", "EMG")}
    mm = MultiChannelNet(br, ("F", "E", "Q")).eval()
    x = {m: _x(i)[0] for i, m in enumerate(br)}
    off = {m: torch.zeros(B) for m in br}
    with torch.no_grad():
        _, aux, _ = mm(x, off)
        for m, net in br.items():
            ref, _ = net(x[m], off[m])
            torch.testing.assert_close(aux[m], ref, atol=1e-5, rtol=1e-5)


def test_s4d_kernel_equals_recurrence():
    torch.manual_seed(0)
    k = S4DKernel(4, 8)
    T = 12
    K = k(T)                                               # (d, T)
    dtA, C = k.discrete()
    # recurrence h_t = exp(dtA) h_{t-1} + u_t (B_bar folded into C), y_t = 2 Re(C h_t): impulse response = K
    h = torch.zeros(4, 4, dtype=torch.cfloat)
    ys = []
    for t in range(T):
        h = dtA.exp() * h + (1.0 if t == 0 else 0.0)
        ys.append(2 * (C * h).sum(-1).real)
    torch.testing.assert_close(torch.stack(ys, -1), K, atol=1e-5, rtol=1e-4)


def test_mlstm_parallel_equals_recurrent():
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 3, 9, 8) for _ in range(3))
    ip, fp = torch.randn(2, 3, 9, 1), torch.randn(2, 3, 9, 1) + 2
    torch.testing.assert_close(mlstm_parallel(q, k, v, ip, fp), mlstm_recurrent(q, k, v, ip, fp), atol=1e-5,
                               rtol=1e-4)


def test_mamba_scan_is_causal():
    torch.manual_seed(0)
    mx = MambaMixer(16).eval()
    x = torch.randn(1, 10, 16)
    y = mx(x)
    x2 = x.clone()
    x2[:, 6:] = torch.randn(1, 4, 16)
    torch.testing.assert_close(mx(x2)[:, :6], y[:, :6])


def test_raw_scale_fixed_monotone_bounded():
    x = torch.linspace(-100, 100, 2001).view(1, 1, -1)
    y = raw_scale(x)
    assert (y.diff(dim=-1) >= 0).all() and y.abs().max() <= 1
    torch.testing.assert_close(raw_scale(torch.full((1, 1, 3), RAW_ZMAX)), torch.ones(1, 1, 3))
    # no dataset statistics: the same input gives the same output whatever the batch contains
    a = torch.randn(1, 1, 3000)
    torch.testing.assert_close(raw_scale(torch.cat([a, 50 * torch.randn(1, 1, 3000)]))[:1], raw_scale(a))
    # EMG gain: offset_db = 20 dB is a factor 10 on the input
    torch.testing.assert_close(raw_scale(a, torch.tensor([20.0])), raw_scale(10 * a))
    assert RAW_K > 0 and RAW_ZMAX > RAW_K


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cuDNN RNN backward check needs a GPU")
def test_frozen_rnn_branches_backward_on_cuda():
    br = {m: ZooChannel(m, "lstm", "gru").cuda() for m in ("EEG", "EOG", "EMG")}
    mm = MultiChannelNet(br, ("F",)).cuda()
    mm.frozen_branches = True
    mm.train()
    for p in mm.branches.parameters():
        p.requires_grad_(False)
    x = {m: _x(i)[0].cuda() for i, m in enumerate(br)}
    logits, _, _ = mm(x)
    logits.sum().backward()
    assert all(p.grad is not None for n, p in mm.named_parameters() if n.startswith("conn."))


def test_band_limited_raw_input():
    m = ZooChannel("EEG", "rawcnnbp", "gru").eval()
    t = torch.arange(3000) / 100.0
    x = (torch.sin(2 * torch.pi * 10 * t) + 3 + torch.sin(2 * torch.pi * 40 * t) + torch.sin(2 * torch.pi * 0.1 * t))
    xb = torch.fft.irfft(torch.fft.rfft(x.view(1, 1, -1), dim=-1) * m.band_mask, n=3000, dim=-1).flatten()
    torch.testing.assert_close(xb, torch.sin(2 * torch.pi * 10 * t), atol=1e-3, rtol=0)   # DC, 0.1 Hz, 40 Hz removed (fp32 FFT)


def test_mlstm_parallel_finite_gradient_with_very_negative_input_gate():
    """i_pre << -88 made exp(-m) overflow: forward finite, backward NaN (xmai-lab/sleep-mechinterp#42)."""
    from physioex_zoo.blocks import mlstm_parallel, mlstm_recurrent
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 4, 29, 16, requires_grad=True) for _ in range(3))
    f_pre = torch.randn(2, 4, 29, 1)
    i_pre = torch.full((2, 4, 29, 1), -200.0, requires_grad=True)
    h = mlstm_parallel(q, k, v, i_pre, f_pre)
    h.sum().backward()
    assert torch.isfinite(h).all()
    assert all(torch.isfinite(t.grad).all() for t in (q, k, v, i_pre))
    # normal regime unchanged: parallel == recurrent
    i_n = torch.randn(2, 4, 29, 1)
    torch.testing.assert_close(mlstm_parallel(q, k, v, i_n, f_pre), mlstm_recurrent(q, k, v, i_n, f_pre),
                               atol=1e-4, rtol=1e-4)


# ------------------------------------------------------------------------------------------------- C2 contract
MODS = ("EEG", "EOG", "EMG")


def _batch(mods=MODS, offsets=True):
    x, off = _x()
    b = {"signals": {m: x for m in mods}}
    if offsets:
        b["offset_db"] = {m: off for m in mods}
    return b


SINGLE = {"zoo": lambda: ZooChannel("EMG", "patchbp", "tf"), "channelnet": lambda: ChannelNet("EEG"),
          "sleeptransformer": lambda: SleepTransformerChannel("EOG")}


@pytest.mark.parametrize("kind", sorted(SINGLE))
def test_single_channel_stage(kind):
    net = SINGLE[kind]().eval()
    assert isinstance(net, SleepStager) and net.n_classes == 5
    spec = net.input_spec
    assert isinstance(spec, InputSpec) and spec.channels == (net.modality,) and spec.fs[net.modality] == 100.0
    b = _batch((net.modality,))
    with torch.no_grad():
        torch.testing.assert_close(net.stage(b), net(b["signals"][net.modality], b["offset_db"][net.modality])[0])
        assert net.stage(b).shape == (B, L, 5)


def test_multichannel_stage_and_wholenight():
    mm = MultiChannelNet({m: ChannelNet(m) for m in MODS}, ("F",)).eval()
    assert isinstance(mm, SleepStager) and mm.n_classes == 5 and mm.input_spec.channels == MODS
    b = _batch()
    with torch.no_grad():
        torch.testing.assert_close(mm.stage(b), mm(b["signals"], b["offset_db"])[0])
        assert mm.stage(_batch(offsets=False)).shape == (B, L, 5)
        wn = WholeNightNet(mm).eval()
        spec = wn.input_spec
        assert isinstance(wn, SleepStager) and spec.needs_lengths and spec.seq_len is None
        torch.testing.assert_close(wn.stage(b), mm.stage(b), atol=1e-5, rtol=1e-5)  # lengths None: same path
        assert wn.stage(dict(b, lengths=torch.tensor([L, L - 1]))).shape == (B, L, 5)


# ---------------------------------------------------------------------------------------------------- registry
def test_registry_members_and_entries():
    ms = registry.members()
    assert len(ms) == 44
    assert sum(m["trainset"] == "mass" for m in ms.values()) == 23
    assert sum(m["trainset"] == "shhs" for m in ms.values()) == 21
    assert {k for k in ms if "bp-" in k} == {"mass/patchbp-gru-s42", "mass/rawcnnbp-gru-s42"}
    for name, m in ms.items():
        assert name == f"{m['trainset']}/{m['epoch']}-{m['seq']}-s{m['seed']}" == m["hf_path"]
        assert m["epoch"] in EPOCH_ENCODERS and m["seq"] in SEQ_ENCODERS
        assert set(m["stages"]) == {"EEG", "EOG", "EMG", "S2_F", "S3_F"}
    ents = registry.entries()
    assert len(ents) == 44 + 9 and "mass/lstm-gru" in ents and "shhs/tf-tf" in ents
    assert sum(k.startswith("fm/") for k in ents) == 9
    e = ents["shhs/lstm-gru"]
    assert e.name == "shhs/lstm-gru" and e.n_classes == 5 and e.input_spec.seq_len == 21
    assert e.input_spec.channels == MODS and e.source.endswith("shhs/lstm-gru-s42/S3_F")


def test_registry_resolves_through_physioex():
    from physioex.models import registry as physioex_registry

    physioex_registry.refresh()
    plugin, entry = physioex_registry.resolve("zoo/mass/mamba-mamba")
    assert plugin == "zoo" and entry.name == "mass/mamba-mamba"
    assert registry.resolve_member("zoo/mass/mamba-mamba") == registry.resolve_member("mass/mamba-mamba-s42")


@pytest.mark.parametrize("name", ["mass/lstm-gru", "shhs/rawcnn-tcn"])
def test_build_is_a_stager(name):
    model = registry.build(name).eval()
    assert isinstance(model, SleepStager) and model.input_spec == registry.input_spec(name)
    with torch.no_grad():
        assert model.stage(_batch()).shape == (B, L, 5)
