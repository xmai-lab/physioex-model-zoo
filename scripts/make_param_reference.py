"""Write tests/data/param_reference.json from the SOURCE code (physioex 39-zoo, 5e2f1c2).

For every member of src/physioex_zoo/registry/members.yaml: parameter count, sorted state_dict
keys and shapes
(per architecture), and two numeric fingerprints (sum of the parameters after torch.manual_seed(0)
construction; sum of the eval-mode logits on a fixed input), so tests/test_param_reference.py
checks that physioex_zoo builds the same models.

Run with the interpreter of the source clone, which has physioex 5e2f1c2's dependencies:

    ~/Code/physioex-channelnet/.venv/bin/python scripts/make_param_reference.py \
        [--src ~/Code/physioex-channelnet]

The source tree is exported with ``git archive`` to a temporary folder and imported from there.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

COMMIT = "5e2f1c2"
ROOT = Path(__file__).resolve().parents[1]
L_FP = 3  # epochs of the fingerprint input


def fingerprint(model, mods, torch):
    torch.manual_seed(1)
    x = {m: torch.randn(1, L_FP, 3000) for m in mods}
    model.eval()
    with torch.no_grad():
        logits = model(x)[0]
    return float(sum(p.double().sum() for p in model.parameters())), float(logits.double().sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(Path.home() / "Code" / "physioex-channelnet"))
    args = ap.parse_args()
    tmp = Path(tempfile.mkdtemp())
    archive = subprocess.run(
        ["git", "-C", args.src, "archive", COMMIT, "physioex"], check=True, capture_output=True
    )
    subprocess.run(["tar", "-x", "-C", str(tmp)], input=archive.stdout, check=True)
    sys.path.insert(0, str(tmp))
    import physioex
    import torch
    from physioex.models.channelnet_mm import MultiChannelNet
    from physioex.models.zoo_channel import ZooChannel

    assert Path(physioex.__file__).resolve().is_relative_to(tmp.resolve()), physioex.__file__

    reg = yaml.safe_load(open(ROOT / "src" / "physioex_zoo" / "registry" / "members.yaml"))
    archs, out = {}, {}
    for name, m in reg["members"].items():
        torch.manual_seed(0)
        kw = m["model"]
        branches = {
            c: ZooChannel(c, m["epoch"], m["seq"], dropout=kw["dropout"]) for c in m["modalities"]
        }
        model = MultiChannelNet(branches, points=kw["points"], hook=kw["hook"])
        arch = f"{m['epoch']}-{m['seq']}"
        keys = sorted([k, list(v.shape)] for k, v in model.state_dict().items())
        assert archs.setdefault(arch, keys) == keys, arch
        psum, lsum = fingerprint(model, m["modalities"], torch)
        out[name] = dict(
            arch=arch,
            n_params=sum(p.numel() for p in model.parameters()),
            param_sum_seed0=psum,
            logits_sum_seed1=lsum,
        )
        print(name, out[name]["n_params"], flush=True)
    ref = dict(
        source=f"physioex@{COMMIT} (branch 39-zoo)",
        torch=torch.__version__,
        fingerprint_seq_len=L_FP,
        members=out,
        architectures=archs,
    )
    dst = ROOT / "tests" / "data" / "param_reference.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w") as f:
        json.dump(ref, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
