"""The original training steps, transcribed line by line for the equivalence gate.

Source: physioex-channelnet branch ``39-zoo`` commit 5e2f1c2, ``physioex/train/bin/``:
``train_channelnet.py`` (S1 inner loop), ``train_channelnet_mm.py`` (S1/S2/S3 inner loop).
Only the optimisation path is kept (seeding, optimizer, scheduler, occlusion, loss, the
non-finite skip, ``sched.step``); data loading, validation and logging are left out. Batches are
the ones the recipes see (tuples for S1, dicts for the multimodal stages), unpacked to the
original variable names. Do not "clean up" this file: it is the reference.

This is a hand transcription, not the fork's code: the gate shows that ``Trainer.fit`` + recipe
reproduces it exactly. Its agreement with 5e2f1c2 is checked separately by an AST-normalised diff
(``reports/parity/z4b_reference_diff.txt``): the only differences are variable names, the batch
unpacking, the skip-counter logging and the ``proof`` protocol's clip at 5 (``grad_clip=5.0`` in
the CLI). Both sides use ``physioex_zoo.fusion.sample_occlusion``, identical to the fork's.
"""

from __future__ import annotations

import torch

from physioex_zoo.fusion import sample_occlusion


def to_dev(d, device):
    return {k: v.to(device, non_blocking=True) for k, v in d.items()}


def train_channelnet_steps(model, batches, device, *, lr, wd, eps, lr_factor, steps):
    """``train_channelnet.py`` with ``optim == "adam"`` (phan / reg protocols)."""
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd, eps=eps)
    crit = torch.nn.CrossEntropyLoss(weight=None, ignore_index=-1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    losses, step = [], 0
    model.train()
    while step < steps:
        for x, y, off in batches:
            logits, _ = model(x.to(device), off.to(device))
            loss = crit(logits.reshape(-1, 5), y.to(device).reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))
            if not torch.isfinite(gn):
                opt.zero_grad(set_to_none=True)
                continue
            opt.step()
            sched.step()
            step += 1
            losses.append(float(loss))
            if step >= steps:
                break
    return losses


def train_channelnet_mm_steps(
    model, batches, device, *, stage, mods, probs, aux, l2sp, wd, eps, lr_factor, steps
):
    """``train_channelnet_mm.py`` inner loop (``--arch mm``)."""
    STAGE_LR = {"S0": (1e-4, None), "S1": (1e-3, None), "S2": (1e-3, None), "S3": (1e-4, 1e-5)}
    theta0 = (
        {n: p.detach().clone() for n, p in model.branches.named_parameters()} if l2sp > 0 else None
    )
    lr_new, lr_branch = STAGE_LR[stage]
    model.frozen_branches = lr_branch is None
    for p in model.branch_parameters():
        p.requires_grad_(lr_branch is not None)
    groups = [{"params": model.new_parameters(), "lr": lr_new}]
    if lr_branch is not None:
        groups.append({"params": model.branch_parameters(), "lr": lr_branch})
    opt = torch.optim.Adam(groups, weight_decay=wd, eps=eps)
    crit = torch.nn.CrossEntropyLoss(ignore_index=-1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    losses, step = [], 0
    model.train()
    while step < steps:
        for b in batches:
            x, off, y = (
                to_dev(b["x"], device),
                to_dev(b["offset_db"], device),
                b["labels"].to(device),
            )
            occ = None if probs is None else sample_occlusion(y.shape[0], probs, mods, device)
            logits, aux_l, _ = model(x, off, occ)
            loss = crit(logits.reshape(-1, 5), y.reshape(-1))
            if aux > 0:
                loss = loss + aux * sum(crit(aux_l[m].reshape(-1, 5), y.reshape(-1)) for m in mods)
            if theta0 is not None:
                loss = loss + l2sp * sum(
                    ((p - theta0[n]) ** 2).sum() for n, p in model.branches.named_parameters()
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))
            if not torch.isfinite(gn):
                opt.zero_grad(set_to_none=True)
                continue
            opt.step()
            sched.step()
            step += 1
            losses.append(float(loss))
            if step >= steps:
                break
    return losses
