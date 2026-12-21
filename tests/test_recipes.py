"""Recipes on physioex's C5 engine: CPU version of the equivalence gate (2 steps, tiny batches) and
unit checks of each recipe. The 20-step gate on MASS runs on a GPU cluster (scripts/cluster/z4b_equivalence.py)."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("physioex.train.engine")

from physioex_zoo.recipes import S1Recipe, S2Recipe, S3Recipe, WholeNightRecipe  # noqa: E402
from physioex_zoo.recipes.equivalence import run_stage  # noqa: E402
from physioex_zoo.registry import build, model_kwargs  # noqa: E402

MEMBER = "mass/lstm-gru-s42"
MODS = ("EEG", "EOG", "EMG")


def _batches(n=2, B=2, L=3, seed=0, mm=True):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        y = torch.randint(0, 5, (B, L), generator=g)
        if mm:
            out.append(
                {
                    "x": {m: torch.randn(B, L, 3000, generator=g) for m in MODS},
                    "offset_db": {m: torch.zeros(B) for m in MODS},
                    "labels": y,
                }
            )
        else:
            out.append((torch.randn(B, L, 3000, generator=g), y, torch.zeros(B)))
    return out


def _model(stage):
    torch.manual_seed(42)
    return build(MEMBER, stage)


@pytest.mark.parametrize("stage", ["S1", "S2", "S3"])
def test_equivalence_cpu(stage):
    points = model_kwargs(MEMBER)["points"]
    model = _model("EEG" if stage == "S1" else "S3_F")
    res = run_stage(stage, model, _batches(mm=stage != "S1"), "cpu", steps=2, points=points)
    assert res["n_steps_ref"] == res["n_steps_recipe"] == 2
    assert res["max_abs_loss_diff"] <= 1e-5
    assert res["max_abs_state_diff"] <= 1e-5
    assert res["max_param_change"] > 1e-5  # the weights did move


def test_s2_freezes_branches_and_variants():
    model = _model("S3_F")
    r = S2Recipe(MODS, model_kwargs(MEMBER)["points"], kappa={"EEG": 0.8, "EOG": 0.7, "EMG": 0.4})
    groups = r.param_groups(model)
    assert len(groups) == 1 and groups[0]["lr"] == 1e-3
    assert not any(p.requires_grad for p in model.branch_parameters())
    assert model.frozen_branches
    v = r.eval_variants()
    assert {"subset:EEG", "subset:EEG+EOG", "alone:EMG"} <= set(v)
    b = r.on_batch(_batches(1)[0], 0)
    assert set(b["occlude"]) == set(MODS)
    model.eval()
    with torch.no_grad():
        for name in ("subset:EEG", "alone:EOG"):
            out = r.forward(model, b, v[name])
            lg, y = r.predictions(out, b, v[name])
            assert lg.shape == (*y.shape, 5) and torch.isfinite(lg).all()
    assert model.disabled == set()


def test_s3_groups_and_l2sp():
    model = _model("S3_F")
    r = S3Recipe(MODS, model_kwargs(MEMBER)["points"], l2sp=1.0)
    groups = r.param_groups(model)
    assert [g["lr"] for g in groups] == [1e-4, 1e-5]
    assert float(r.regularizer(model)) == 0.0
    with torch.no_grad():
        next(model.branches.parameters()).add_(1.0)
    assert float(r.regularizer(model)) > 0
    r2 = S3Recipe(MODS, l2sp=1.0)
    r2.load_state_dict(r.state_dict())
    assert r2.theta0 is not None


def test_s1_recipe_shapes():
    model = _model("EEG")
    r = S1Recipe()
    b = _batches(1, mm=False)[0]
    out = r.forward(model, b)
    assert out.shape == (2, 3, 5) and torch.isfinite(r.loss(out, b))


def test_wholenight_recipe_loss_and_progress():
    from physioex_zoo.channel import ChannelNet
    from physioex_zoo.fusion import MultiChannelNet, WholeNightNet

    torch.manual_seed(0)  # WholeNightNet wraps the ChannelNet-based S3-F model
    mm = MultiChannelNet({m: ChannelNet(m) for m in MODS}, points=["F"])
    net = WholeNightNet(mm, loops=2)
    r = WholeNightRecipe(MODS, kappa={"EEG": 0.8, "EOG": 0.7, "EMG": 0.4}, deep_sup=0.5)
    b = _batches(1, B=2, L=4)[0]
    b["labels"][1, 3] = -1
    b["lengths"] = torch.tensor([4, 3])
    assert r.progress(b) == 7
    assert len(r.param_groups(net)) >= 2
    b = r.on_batch(b, 0)
    out = r.forward(net, b)
    loss = r.loss(out, b)
    assert torch.isfinite(loss)
    loss.backward()


def test_cli_help_and_recipe_wiring(capsys):
    from physioex_zoo import cli

    for cmd in ("train", "eval"):
        with pytest.raises(SystemExit) as e:
            cli.main([cmd, "--help"])
        assert e.value.code == 0
        assert "--member" in capsys.readouterr().out
    ap = cli.build_parser()
    for stage, cls in (
        ("S1", S1Recipe),
        ("S2", S2Recipe),
        ("S3", S3Recipe),
        ("WN", WholeNightRecipe),
    ):
        args = ap.parse_args(
            [
                "train",
                "--member",
                MEMBER,
                "--stage",
                stage,
                "--out",
                "x",
                "--kappa",
                "EEG=0.8",
                "EOG=0.7",
                "EMG=0.4",
            ]
        )
        assert isinstance(cli.make_recipe(args), cls)


def _args(*extra):
    from physioex_zoo import cli

    return cli.build_parser().parse_args(["train", "--member", MEMBER, "--out", "x", *extra])


def test_cli_refuses_missing_kappa():
    from physioex_zoo import cli

    for stage in ("S2", "S3", "WN"):
        with pytest.raises(cli.CLIError, match="--kappa"):
            cli.make_recipe(_args("--stage", stage), need_kappa=True)
    assert isinstance(
        cli.make_recipe(_args("--stage", "S2", "--no-occlusion"), need_kappa=True), S2Recipe
    )


def test_cli_s1_protocols():
    import numpy as np

    from physioex_zoo import cli

    with pytest.raises(cli.CLIError, match="patience"):
        cli.s1_protocol(_args("--stage", "S1", "--protocol", "phan"))
    assert cli.s1_protocol(_args("--stage", "S1", "--protocol", "phan", "--patience", "100"))
    with pytest.raises(cli.CLIError, match="unknown protocol"):
        cli.s1_protocol(_args("--stage", "S1", "--protocol", "nope"))

    class N:
        y = np.array([0, 1, 1, 2, 2, 2, 3, 4, -1])

    r = cli.make_recipe(_args("--stage", "S1", "--protocol", "proof"), [N()], need_kappa=True)
    assert r.lstm_input_wd == pytest.approx(1e-3) and r.class_weights is not None
    r = cli.make_recipe(_args("--stage", "S1", "--protocol", "reg123"), [N()], need_kappa=True)
    assert r.class_weights is None and r.lstm_input_wd is None


def test_cli_wholenight_zoo_member_fails_clearly():
    from physioex_zoo import cli

    with pytest.raises(cli.CLIError, match="ZooChannel"):
        cli.make_model(_args("--stage", "WN"))
