"""Run folders and run.json: what makes a run reproducible."""

from __future__ import annotations

import datetime as dt
import json
import random
import subprocess
import warnings
from pathlib import Path
from typing import Any


def git_state() -> dict[str, Any]:
    """Return the current commit and whether the working tree has uncommitted changes."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": dirty}


def run_dir(root: str | Path, issue: int, slug: str, date: dt.date | None = None) -> Path:
    """Build outputs/<repo>/<YYYY-MM-DD>_<issue>_<slug>/ under `root`."""
    date = date or dt.date.today()
    return Path(root) / f"{date.isoformat()}_{issue}_{slug}"


def seed_everything(seed: int) -> None:
    """Seed python, numpy and torch when they are installed."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def write_run_json(folder: Path, config: dict[str, Any], seed: int, issue: int) -> Path:
    """Write run.json with commit, config, seed and issue. Warn if the tree is dirty."""
    state = git_state()
    if state["dirty"]:
        warnings.warn(
            "Uncommitted changes: this run cannot be reproduced from its commit.", stacklevel=2
        )
    folder.mkdir(parents=True, exist_ok=True)
    payload = {
        "issue": issue,
        "seed": seed,
        "git": state,
        "started": dt.datetime.now().isoformat(timespec="seconds"),
        "config": config,
    }
    path = folder / "run.json"
    path.write_text(json.dumps(payload, indent=2, default=str))
    return path
