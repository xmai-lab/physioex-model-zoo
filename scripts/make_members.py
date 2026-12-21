"""Write (or check) src/physioex_zoo/registry/members.yaml from the staged run.json files.

The staging folder mirrors the Hugging Face repo:
``<root>/<trainset>/<epoch>-<seq>-s<seed>/{EEG,EOG,EMG,S2_F,S3_F}/run.json`` (+ ``best.pt``).
Per member, the branch configs (EEG/EOG/EMG) give ``epoch_enc``, ``seq_enc`` and the resolved
dropout (0.0 when absent, as the S2/S3 trainer does); the S3_F config gives ``seq_len``,
``points``, ``hook``, ``modalities`` and ``seed``. No path of the run.json files enters the YAML.

    python scripts/make_members.py --root <staging dir>            # write members.yaml
    python scripts/make_members.py --root <staging dir> --check    # compare with run.json

``--check`` writes the aggregate result to tests/data/members_check.json (counts only, no
paths) and exits 1 on
any mismatch.
"""

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
YAML = ROOT / "src" / "physioex_zoo" / "registry" / "members.yaml"
CHECK = ROOT / "tests" / "data" / "members_check.json"
HF_REPO = "xmai-lab/physioex-zoo"
TRAINSETS = ("mass", "shhs")
STAGES = ("EEG", "EOG", "EMG", "S2_F", "S3_F")
CHECKED = (
    "trainset",
    "epoch",
    "seq",
    "seed",
    "seq_len",
    "stages",
    "modalities",
    "points",
    "hook",
    "dropout",
)

HEADER = """\
# Published members of the zoo (HF repo {repo}), one entry per <trainset>/<epoch>-<seq>-s<seed>.
# Written by scripts/make_members.py from the run.json files of the staged upload
# (S3_F config + branch configs);
# checked against them with --check (aggregate in tests/data/members_check.json).
# model: kwargs of MultiChannelNet (points, hook) and of each ZooChannel branch
# (epoch, seq, dropout), branches in the order of `modalities`.
# The published S3_F state_dict loads with strict=True into registry.build(name).
"""


def _cfg(path: Path) -> dict:
    return json.loads(path.read_text())["config"]


def extract(root: Path) -> dict:
    """{member: flat fields} read from the run.json files under ``root``."""
    out = {}
    for t in TRAINSETS:
        for d in sorted(p for p in (root / t).iterdir() if p.is_dir() and "-s" in p.name):
            s3 = _cfg(d / "S3_F" / "run.json")
            brs = [_cfg(d / m / "run.json") for m in s3["modalities"]]
            assert all(b["arch"] == "zoo" for b in brs), d.name
            ep = {b["epoch_enc"] for b in brs}
            sq = {b["seq_enc"] for b in brs}
            dr = {float((b.get("resolved") or {}).get("dropout") or 0.0) for b in brs}
            assert len(ep) == len(sq) == len(dr) == 1, d.name
            f = dict(
                trainset=t,
                epoch=ep.pop(),
                seq=sq.pop(),
                seed=s3["seed"],
                seq_len=s3["seq_len"],
                stages=[s for s in STAGES if (d / s / "best.pt").exists()],
                modalities=list(s3["modalities"]),
                points=list(s3["points"]),
                hook=s3["hook"],
                dropout=dr.pop(),
            )
            assert d.name == f"{f['epoch']}-{f['seq']}-s{f['seed']}", d.name
            out[f"{t}/{d.name}"] = f
    return out


def flat(entry: dict) -> dict:
    """Fields of a members.yaml entry, flattened like ``extract``."""
    m = entry["model"]
    f = {
        k: entry[k] for k in ("trainset", "epoch", "seq", "seed", "seq_len", "stages", "modalities")
    }
    f.update(points=m["points"], hook=m["hook"], dropout=float(m["dropout"]))
    return f


def write(members: dict) -> None:
    lines = [HEADER.format(repo=HF_REPO).rstrip("\n"), f"hf_repo: {HF_REPO}", "members:"]
    for name, f in members.items():
        lines += [
            f"  {name}:",
            f"    trainset: {f['trainset']}",
            f"    epoch: {f['epoch']}",
            f"    seq: {f['seq']}",
            f"    seed: {f['seed']}",
            f"    seq_len: {f['seq_len']}",
            f"    stages: [{', '.join(f['stages'])}]",
            f"    modalities: [{', '.join(f['modalities'])}]",
            "    model:",
            f"      points: [{', '.join(f['points'])}]",
            f"      hook: {f['hook']}",
            f"      dropout: {f['dropout']}",
            f"    hf_path: {name}",
        ]
    YAML.write_text("\n".join(lines) + "\n")
    assert {k: flat(v) for k, v in yaml.safe_load(YAML.read_text())["members"].items()} == members


def check(members: dict) -> int:
    reg = yaml.safe_load(YAML.read_text())
    yml = {k: flat(v) for k, v in reg["members"].items()}
    bad = {}
    for name in sorted(set(yml) | set(members)):
        if name not in yml or name not in members:
            bad[name] = ["missing in " + ("yaml" if name not in yml else "run.json")]
            continue
        diff = [k for k in CHECKED if yml[name][k] != members[name][k]]
        diff += [] if reg["members"][name]["hf_path"] == name else ["hf_path"]
        if diff:
            bad[name] = diff
    res = dict(
        source="run.json of the staged upload (S3_F config + EEG/EOG/EMG branch configs)",
        fields=list(CHECKED) + ["hf_path"],
        members_yaml=len(yml),
        members_staged=len(members),
        per_trainset={t: sum(f["trainset"] == t for f in members.values()) for t in TRAINSETS},
        members_mismatched=len(bad),
        mismatches=bad,
    )
    CHECK.parent.mkdir(parents=True, exist_ok=True)
    CHECK.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "mismatches"}))
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--root", required=True, type=Path, help="staging folder with <trainset>/<member>/<stage>"
    )
    ap.add_argument(
        "--check", action="store_true", help="compare members.yaml with the run.json files"
    )
    args = ap.parse_args()
    members = extract(args.root.expanduser())
    if args.check:
        sys.exit(check(members))
    write(members)
    print(f"wrote {len(members)} members")


if __name__ == "__main__":
    main()
