"""Minimal training entry point.

Usage (on the cluster):
    uv run python scripts/train.py --config configs/example.yaml --issue 12 --slug baseline

It creates outputs/<repo>/<YYYY-MM-DD>_<issue>_<slug>/run.json and leaves the training to you.
For Ultralytics YOLO, pass the same folder to the trainer:
    model.train(..., project=str(folder.parent), name=folder.name, exist_ok=True)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from physioex_zoo.runs import run_dir, seed_everything, write_run_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--issue", required=True, type=int, help="Experiment issue number")
    parser.add_argument("--slug", required=True, help="short name, e.g. baseline")
    parser.add_argument("--outputs", default="outputs", type=Path)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    seed = int(config.get("seed", 0))
    seed_everything(seed)

    repo = Path.cwd().name
    folder = run_dir(args.outputs / repo, args.issue, args.slug)
    write_run_json(folder, config, seed, args.issue)
    print(f"Run folder: {folder}")

    # Training goes here.


if __name__ == "__main__":
    main()
