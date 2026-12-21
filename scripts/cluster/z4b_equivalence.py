"""Z4b: 20-step equivalence of the original loop vs Trainer.fit + recipe (xmai-lab/physioex-model-zoo#15).

Member lstm-gru, trainset MASS (shipped split mass_fold0, training subjects), stages S1 (EEG
branch), S2 and S3. Batches (batch 32, L 20, stride 1, shuffled with seed 42) are drawn once,
cached in ``--out/batches_<stage>.pt`` and fed to both sides. Deterministic mode, fp32, no AMP.
The report holds aggregate numbers only (losses, differences), no subject ids and no paths.

    python scripts/cluster/z4b_equivalence.py --v2-root <cache v2 root> --out <run folder> --report <json>
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import torch

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

MEMBER = "mass/lstm-gru-s42"
MODS = ["EEG", "EOG", "EMG"]


def batches_for(stage, nights_mm, nights_eeg, n, B, L, seed):
    from torch.utils.data import DataLoader

    from physioex_zoo.data import SequenceDataset
    from physioex_zoo.recipes.data import MultiSequenceDataset, collate_mm

    g = torch.Generator().manual_seed(seed)
    if stage == "S1":
        dl = DataLoader(
            SequenceDataset(nights_eeg, L, stride=1), batch_size=B, shuffle=True, generator=g
        )
    else:
        dl = DataLoader(
            MultiSequenceDataset(nights_mm, L, stride=1),
            batch_size=B,
            shuffle=True,
            generator=g,
            collate_fn=collate_mm,
        )
    it = iter(dl)
    return [next(it) for _ in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument(
        "--subjects", type=int, default=8, help="training subjects per MASS subset used"
    )
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    from physioex_zoo.data import load_nights, load_split
    from physioex_zoo.recipes.data import align_nights
    from physioex_zoo.recipes.equivalence import GATE, run_stage
    from physioex_zoo.registry import build, model_kwargs

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    split = load_split("mass_fold0")
    per_mod = {m: [] for m in MODS}
    for ds, parts in split.items():
        subs = parts["train"][: args.subjects]
        for m in MODS:
            per_mod[m] += load_nights(ds, m, subjects=subs, root=args.v2_root)[0]
    nights_mm = align_nights(per_mod, MODS)
    L = model_kwargs(MEMBER)["seq_len"]
    points = model_kwargs(MEMBER)["points"]

    stages = []
    for stage in ("S1", "S2", "S3"):
        bp = out / f"batches_{stage}.pt"
        if bp.exists():
            batches = torch.load(bp, weights_only=False)
        else:
            batches = batches_for(stage, nights_mm, per_mod["EEG"], args.steps, args.batch, L, 42)
            torch.save(batches, bp)
        torch.manual_seed(42)
        model = build(MEMBER, "EEG" if stage == "S1" else "S3_F")
        t = time.time()
        res = run_stage(stage, model, batches, device, steps=args.steps, points=points)
        res.update(
            seconds=round(time.time() - t, 1),
            settings=GATE[stage],
            branch="EEG" if stage == "S1" else None,
        )
        print(
            stage,
            {k: res[k] for k in ("max_abs_loss_diff", "max_abs_state_diff", "max_param_change")},
            flush=True,
        )
        stages.append(res)

    sha = subprocess.run(
        ["git", "-C", str(Path(__file__).parents[2]), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
    ).stdout.strip() or os.environ.get("ZOO_SHA")
    import physioex

    report = {
        "issue": "xmai-lab/physioex-model-zoo#15",
        "what": "original loop (physioex-channelnet 39-zoo 5e2f1c2, transcribed in "
        "physioex_zoo.recipes.reference) vs Trainer.fit + recipe, same init (seed 42), same cached batches",
        "member": MEMBER,
        "trainset": "MASS (mass_fold0 training subjects)",
        "batch": args.batch,
        "seq_len": L,
        "precision": "fp32, no AMP, torch.use_deterministic_algorithms(True)",
        "device": torch.cuda.get_device_name(0) if device == "cuda" else platform.processor(),
        "torch": torch.__version__,
        "physioex": getattr(physioex, "__version__", "?") + " (cache-v2 ff13a40)",
        "zoo_commit": sha,
        "tolerance": 1e-5,
        "stages": stages,
        "pass": all(
            s["max_abs_loss_diff"] <= 1e-5 and s["max_abs_state_diff"] <= 1e-5 for s in stages
        ),
    }
    Path(args.report).write_text(json.dumps(report, indent=2))
    print("DONE pass" if report["pass"] else "DONE fail", flush=True)


if __name__ == "__main__":
    main()
