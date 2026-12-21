"""Command-line interface: ``physioex-zoo``.

``physioex-zoo train``: ``Trainer.fit`` + the recipe of the stage + the member's model +
:mod:`physioex_zoo.data` (cache v2, published split via ``load_split``).
``physioex-zoo eval``: ``evaluate_recipe``
with voting over windows of the member's sequence length, on whole nights, for the default and
every recipe variant (modality subsets, connection ablations, branches alone).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from physioex_zoo import __version__

MODS = ("EEG", "EOG", "EMG")
STAGES = ("S1", "S2", "S3", "WN")


def _kappa(items: Sequence[str] | None) -> dict[str, float] | None:
    return {k: float(v) for k, v in (s.split("=") for s in items)} if items else None


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--member", required=True, help="zoo member, e.g. mass/lstm-gru-s42")
    p.add_argument("--stage", required=True, choices=STAGES)
    p.add_argument("--modality", default="EEG", choices=MODS, help="S1: the branch to train")
    p.add_argument(
        "--split",
        default="mass_fold0",
        help="published split (mass_fold0, shhs1), downloaded by load_split",
    )
    p.add_argument("--v2-root", default=None, help="cache v2 root (default $PHYSIOEX_CACHE_DIR/v2)")
    p.add_argument(
        "--kappa",
        nargs="*",
        default=None,
        metavar="M=K",
        help="branch kappas for the occlusion probabilities, e.g. EEG=0.78 EOG=0.74 EMG=0.42",
    )
    p.add_argument("--device", default="cuda", help="cuda or cpu")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=2)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="physioex-zoo", description="Pretrained sleep-staging models for physioex."
    )
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="cmd")

    t = sub.add_parser("train", help="train one stage of a member with Trainer.fit + recipe")
    _common(t)
    t.add_argument("--out", required=True, help="run folder (best.pt, last.pt, metrics.jsonl)")
    t.add_argument(
        "--branches", default=None, help="S2: folder with <M>/best.pt of the S1 branches"
    )
    t.add_argument(
        "--init", default=None, help="S3 / WN: run folder whose best.pt starts the stage"
    )
    t.add_argument(
        "--protocol", default="reg123", help="S1 protocol (physioex_zoo.recipes.PROTOCOLS)"
    )
    t.add_argument(
        "--steps", type=int, default=None, help="step budget (default: protocol / passes)"
    )
    t.add_argument("--passes", type=int, default=10)
    t.add_argument("--val-every", type=int, default=None)
    t.add_argument("--select", default=None, choices=["loss", "kappa"])
    t.add_argument("--patience", type=int, default=None)
    t.add_argument("--min-vals", type=int, default=0)
    t.add_argument("--lr", type=float, default=None, help="S1 learning rate (default: protocol)")
    t.add_argument("--wd", type=float, default=None)
    t.add_argument("--eps", type=float, default=None)
    t.add_argument("--aux", type=float, default=0.3)
    t.add_argument("--no-occlusion", action="store_true")
    t.add_argument("--l2sp", type=float, default=0.0)
    t.add_argument("--warmup", type=int, default=None, help="S3 warmup steps (default: one pass)")
    t.add_argument("--budget-passes", type=float, default=30.0, help="WN: labelled-epoch passes")
    t.add_argument("--n-vals", type=int, default=30, help="WN: validations")
    t.add_argument("--minutes", type=float, default=None, help="wall-clock budget")
    t.add_argument("--suspend-minutes", type=float, default=None)
    t.add_argument("--checkpoint-every-minutes", type=float, default=60.0)
    t.add_argument("--resume", action="store_true")
    t.add_argument("--seed", type=int, default=42)

    e = sub.add_parser("eval", help="voting evaluation with evaluate_recipe")
    _common(e)
    e.add_argument("--ckpt", required=True, help="state_dict (best.pt) of the stage")
    e.add_argument("--part", default="test", choices=["train", "valid", "test"])
    e.add_argument("--no-variants", action="store_true", help="default variant only")
    e.add_argument("--json", default=None, help="write the results here")
    return ap


# ------------------------------------------------------------------------------------------------
class CLIError(SystemExit):
    """Configuration error: printed and exit code 2."""

    def __init__(self, msg: str):
        super().__init__(f"physioex-zoo: error: {msg}")


def s1_protocol(args) -> dict:
    """The S1 protocol, checked: every key of it is honoured by the CLI or the run is refused."""
    from physioex_zoo.recipes import PROTOCOLS

    if args.protocol not in PROTOCOLS:
        raise CLIError(f"unknown protocol {args.protocol!r}; known: {sorted(PROTOCOLS)}")
    P = dict(PROTOCOLS[args.protocol])
    if P.get("patience_unit") == "pass" and args.patience is None:
        raise CLIError(
            f"protocol {args.protocol!r} counts patience in passes, which Trainer.fit does not "
            "support (it counts validations): pass --patience N (validations without improvement)"
        )
    return P


def make_recipe(args, train_nights=None, need_kappa: bool = False):
    """Recipe of ``args.stage``. ``need_kappa`` (training): the occlusion of S2/S3/WN needs the
    branch kappas; without ``--kappa`` (and without ``--no-occlusion``) the run is refused."""
    from physioex_zoo import recipes as R
    from physioex_zoo.registry import model_kwargs

    points = model_kwargs(args.member)["points"]
    kappa, occ = _kappa(args.kappa), not getattr(args, "no_occlusion", False)
    if need_kappa and args.stage != "S1" and occ:
        if not kappa or set(kappa) != set(MODS):
            raise CLIError(
                f"stage {args.stage} occludes modalities with p_m = 0.5 kappa_m / max kappa: pass "
                "--kappa EEG=<k> EOG=<k> EMG=<k> (test kappa of each S1 branch) or --no-occlusion"
            )
    aux = getattr(args, "aux", 0.3)
    if args.stage == "S1":
        P = s1_protocol(args) if need_kappa else {}
        w, wd = None, P.get("wd", 0.0) if args.wd is None else args.wd
        if P.get("weighted"):
            import numpy as np
            import torch

            from physioex_zoo.data import class_counts

            counts = class_counts(train_nights)
            w = torch.tensor(counts.sum() / np.maximum(counts, 1) / 5, dtype=torch.float32)
            w = w / w.mean()
        if P.get("optim") == "adamw":  # proof: LSTM input weights decayed 10x
            return R.S1Recipe(class_weights=w, lstm_input_wd=10 * wd, wd=wd)
        return R.S1Recipe(class_weights=w)
    if args.stage == "S2":
        return R.S2Recipe(MODS, points, kappa=kappa, occlusion=occ, aux=aux)
    if args.stage == "S3":
        return R.S3Recipe(
            MODS, points, kappa=kappa, occlusion=occ, aux=aux, l2sp=getattr(args, "l2sp", 0.0)
        )
    return R.WholeNightRecipe(MODS, kappa=kappa, occlusion=occ, aux=aux)


def make_model(args):
    import torch

    from physioex_zoo.registry import build

    if args.stage == "S1":
        return build(args.member, args.modality)
    model = build(args.member, "S3_F")
    if args.stage == "S2" and getattr(args, "branches", None):
        for m in model.mods:
            sd = torch.load(Path(args.branches) / m / "best.pt", map_location="cpu")
            model.branches[m].load_state_dict(sd)
    if args.stage in ("S3", "WN") and getattr(args, "init", None):
        model.load_state_dict(torch.load(Path(args.init) / "best.pt", map_location="cpu"))
    if args.stage == "WN":
        from physioex_zoo.fusion import WholeNightNet

        if not all(hasattr(model.branches[m], "seq_rnn") for m in model.mods):
            raise CLIError(
                f"--stage WN: {args.member} has ZooChannel branches; WholeNightNet "
                "(physioex_zoo.fusion) wraps ChannelNet-based S3 models only (it needs the "
                "branches' seq_rnn stack). See docs/recipes.md."
            )
        model = WholeNightNet(model)
    return model


def _nights(args, part: str):
    from physioex_zoo.data import load_nights, load_split
    from physioex_zoo.recipes.data import align_nights

    split = load_split(args.split)
    mods = (args.modality,) if args.stage == "S1" else MODS
    per = {m: [] for m in mods}
    for ds, parts in split.items():
        for m in mods:
            per[m] += load_nights(ds, m, subjects=parts[part], root=args.v2_root)[0]
    return per[args.modality] if args.stage == "S1" else align_nights(per, list(MODS))


def _loader(args, nights, L, train: bool):
    from torch.utils.data import DataLoader

    from physioex_zoo.data import NightDataset, SequenceDataset
    from physioex_zoo.recipes.data import (
        MultiNightDataset,
        MultiSequenceDataset,
        collate_mm,
        collate_mm_nights,
    )

    if not train or args.stage == "WN":  # whole nights (voting evaluation / whole-night training)
        if args.stage == "S1":
            return DataLoader(NightDataset(nights), batch_size=1, num_workers=args.num_workers)
        bs = args.batch if train else 1
        return DataLoader(
            MultiNightDataset(nights),
            batch_size=bs,
            shuffle=train,
            collate_fn=collate_mm_nights,
            num_workers=args.num_workers,
        )
    if args.stage == "S1":
        P = s1_protocol(args)
        if P.get("sampler") == "random":  # re-cut every pass: Trainer.fit calls set_epoch
            from physioex_zoo.data import RandomOffsetSequences

            ds = RandomOffsetSequences(nights, L, max_shift=P.get("max_shift", 300), seed=args.seed)
        else:
            ds = SequenceDataset(nights, L, stride=P["stride"])
        return DataLoader(ds, batch_size=P["batch"], shuffle=True, num_workers=args.num_workers)
    return DataLoader(
        MultiSequenceDataset(nights, L, stride=1),
        batch_size=args.batch,
        shuffle=True,
        collate_fn=collate_mm,
        num_workers=args.num_workers,
    )


def cmd_train(args) -> int:
    import torch
    from physioex.train.trainer import Trainer

    from physioex_zoo import recipes as R
    from physioex_zoo.registry import model_kwargs

    L = model_kwargs(args.member)["seq_len"]
    if args.stage == "S1":
        L = s1_protocol(args).get("seq_len", L)
    model = make_model(args)
    train_nights = _nights(args, "train")
    recipe = make_recipe(args, train_nights, need_kappa=True)
    train_dl = _loader(args, train_nights, L, train=True)
    valid_dl = _loader(args, _nights(args, "valid"), L, train=False)
    n = len(train_dl)
    kw = dict(
        patience=args.patience,
        min_vals=args.min_vals,
        max_minutes=args.minutes,
        suspend_minutes=args.suspend_minutes,
        resume=args.resume,
        seed=args.seed,
        checkpoint_every_minutes=args.checkpoint_every_minutes,
        nonfinite="skip",
        select=args.select or "loss",
        voting_L=L,
    )
    if args.stage == "S1":
        P = s1_protocol(args)
        steps = args.steps or P.get("steps") or P.get("max_passes", args.passes) * n
        lr = args.lr or P["lr"]
        wd = P["wd"] if args.wd is None else args.wd
        kw.update(
            lr=lr,
            weight_decay=wd,
            adam_eps=args.eps or P.get("eps", 1e-8),
            max_steps=steps,
            val_every=args.val_every
            or P.get("val_every")
            or max(1, int(P.get("val_ratio", 0.1) * n)),
            select=args.select or P["select"],
            patience=args.patience if args.patience is not None else P.get("patience"),
            min_vals=args.min_vals or P.get("min_vals", 0),
            lr_schedule=R.cosine(steps) if P.get("sched") == "cosine" else R.constant,
        )
        if args.protocol == "proof":  # original: gradient norm clipped at 5 in the proof protocol
            kw["grad_clip"] = 5.0
        if P.get("optim") == "adamw":
            kw["optimizer"] = torch.optim.AdamW(recipe.param_groups(model), lr=lr)
    elif args.stage in ("S2", "S3"):
        steps = args.steps or args.passes * n
        kw.update(
            weight_decay=args.wd or 0.0,
            adam_eps=args.eps or 1e-8,
            max_steps=steps,
            val_every=args.val_every or max(1, int(0.1 * n)),
        )
        if args.stage == "S3":
            kw.update(
                lr_schedule=R.warmup_cosine(args.warmup or n, steps),
                validate_at_start=True,
                start_competes=True,
            )
        else:
            kw.update(lr_schedule=R.constant)
    else:
        epochs = sum(int((nt.y >= 0).sum()) for nt in train_dl.dataset.nights)
        budget = int(args.budget_passes * epochs)
        kw.update(
            weight_decay=0.0,
            budget=budget,
            nonfinite="raise",
            val_every=[int(budget * (i + 1) / args.n_vals) for i in range(args.n_vals)],
            lr_schedule=R.warmup_cosine_fraction(0.05),
            validate_at_start=True,
            start_competes=True,
            voting_L=None,
        )
    gpu = 0 if args.device.startswith("cuda") and torch.cuda.is_available() else None
    res = Trainer.fit(
        model, (train_dl, valid_dl), recipe=recipe, checkpoint_path=args.out, gpu_id=gpu, **kw
    )
    print(f"{res.status} at step {res.step}; best {res.best_path}")
    return 0


def cmd_eval(args) -> int:
    import torch
    from physioex.train.engine import evaluate_recipe

    from physioex_zoo.registry import model_kwargs

    L = model_kwargs(args.member)["seq_len"]
    model = make_model(args)
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
    dev = args.device if args.device.startswith("cpu") or torch.cuda.is_available() else "cpu"
    dl = _loader(args, _nights(args, args.part), L, train=False)
    res = evaluate_recipe(
        model.to(dev),
        make_recipe(args),
        dl,
        dev,
        voting_L=None if args.stage == "WN" else L,
        variants=not args.no_variants,
    )
    text = json.dumps(res, indent=2)
    if args.json:
        Path(args.json).write_text(text)
    print(text)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of the ``physioex-zoo`` script."""
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.cmd == "train":
        return cmd_train(args)
    if args.cmd == "eval":
        return cmd_eval(args)
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
