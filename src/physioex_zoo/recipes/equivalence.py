"""Equivalence gate: original training loop vs ``Trainer.fit`` + recipe, same init, same batches.

Both sides start from deep copies of one model, are seeded with ``seed_everything(seed)`` right
before they start (``Trainer.fit`` seeds itself with ``seed``), see the same list of batches, run
``steps`` optimizer steps in fp32 without AMP, and are compared step by step (loss) and at the end
(every state_dict tensor). ``max_param_change`` (largest change of a parameter from the init) shows
that the run did move the weights.
"""

from __future__ import annotations

import copy
import tempfile
from typing import Any

import torch

from physioex_zoo.recipes import reference
from physioex_zoo.recipes.common import constant, cosine, warmup_cosine
from physioex_zoo.recipes.s1 import S1Recipe
from physioex_zoo.recipes.s2 import S2Recipe
from physioex_zoo.recipes.s3 import S3Recipe

# Gate settings per stage: optimizer values of the published protocols (S1 reg123: Adam 1e-4,
# wd 1e-4, cosine; S2: 1e-3 frozen branches; S3: 1e-4 / 1e-5, warmup + cosine, L2-SP), with a
# short warmup / horizon so that 20 steps move the weights.
GATE = {
    "S1": dict(lr=1e-4, wd=1e-4, eps=1e-8, total=40),
    "S2": dict(wd=0.0, eps=1e-8, aux=0.3, l2sp=0.0),
    "S3": dict(wd=0.0, eps=1e-8, aux=0.3, l2sp=1e-3, warmup=5, total=40),
}
KAPPA = {"EEG": 0.75, "EOG": 0.70, "EMG": 0.40}  # occlusion probabilities (gate only)


def _deterministic(on: bool = True) -> None:
    torch.use_deterministic_algorithms(on, warn_only=False)


def _recipe_run(model, batches, recipe, device, steps, **kw) -> list[float]:
    from physioex.train.trainer import Trainer

    gpu = 0 if torch.device(device).type == "cuda" else None
    with tempfile.TemporaryDirectory() as d:
        res = Trainer.fit(
            model,
            (batches, None),
            recipe=recipe,
            checkpoint_path=d,
            gpu_id=gpu,
            voting_L=None,
            val_every=10**9,
            max_steps=steps,
            logger=None,
            **kw,
        )
    return list(res.train_losses)


def run_stage(
    stage: str,
    model: torch.nn.Module,
    batches: list,
    device="cpu",
    steps: int = 20,
    seed: int = 42,
    mods=("EEG", "EOG", "EMG"),
    points=(),
) -> dict[str, Any]:
    """Run both sides for ``stage`` (``S1`` = single branch, ``S2``, ``S3``) and compare."""
    from physioex.train.trainer import seed_everything

    g = GATE[stage]
    _deterministic(True)
    init = copy.deepcopy(model).to(device)
    ref_m, new_m = copy.deepcopy(init), copy.deepcopy(init)
    try:
        if stage == "S1":
            f = cosine(g["total"])
            seed_everything(seed)
            ref = reference.train_channelnet_steps(
                ref_m,
                batches,
                device,
                lr=g["lr"],
                wd=g["wd"],
                eps=g["eps"],
                lr_factor=lambda s: f(s),
                steps=steps,
            )
            new = _recipe_run(
                new_m,
                batches,
                S1Recipe(),
                device,
                steps,
                lr=g["lr"],
                weight_decay=g["wd"],
                adam_eps=g["eps"],
                lr_schedule=f,
                nonfinite="skip",
                seed=seed,
            )
        else:
            f = warmup_cosine(g["warmup"], g["total"]) if stage == "S3" else constant
            from physioex_zoo.fusion import occlusion_probs

            seed_everything(seed)
            ref = reference.train_channelnet_mm_steps(
                ref_m,
                batches,
                device,
                stage=stage,
                mods=list(mods),
                probs=occlusion_probs(KAPPA),
                aux=g["aux"],
                l2sp=g["l2sp"],
                wd=g["wd"],
                eps=g["eps"],
                lr_factor=lambda s: f(s),
                steps=steps,
            )
            cls = S3Recipe if stage == "S3" else S2Recipe
            kw = {"l2sp": g["l2sp"]} if stage == "S3" else {}
            recipe = cls(mods, points, kappa=KAPPA, aux=g["aux"], **kw)
            new = _recipe_run(
                new_m,
                batches,
                recipe,
                device,
                steps,
                weight_decay=g["wd"],
                adam_eps=g["eps"],
                lr_schedule=f,
                nonfinite="skip",
                seed=seed,
            )
    finally:
        _deterministic(False)
    sd_r, sd_n, sd_0 = ref_m.state_dict(), new_m.state_dict(), init.state_dict()
    loss_diff = [abs(a - b) for a, b in zip(ref, new, strict=False)]
    return {
        "stage": stage,
        "steps": steps,
        "n_steps_ref": len(ref),
        "n_steps_recipe": len(new),
        "losses_ref": ref,
        "losses_recipe": new,
        "max_abs_loss_diff": max(loss_diff) if loss_diff and len(ref) == len(new) else float("inf"),
        "max_abs_state_diff": max(
            float((sd_r[k].float() - sd_n[k].float()).abs().max()) for k in sd_r if sd_r[k].numel()
        ),
        "max_param_change": max(
            float((sd_r[k].float() - sd_0[k].float()).abs().max()) for k in sd_r if sd_r[k].numel()
        ),
    }
