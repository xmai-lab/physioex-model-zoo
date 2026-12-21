"""Input parity of ``physioex_zoo.data`` (cache v2) against the v1 loader (physioex ``5e2f1c2``).

For 5 MASS nights (one per subset) and 5 SHHS-1 nights (spread over the index, one of them in a
``.001`` shard) and each modality EEG/EOG/EMG, compares the prepared nights and every sequence of
``SequenceDataset`` (L=21) and of ``RandomOffsetSequences`` (L=20, max_shift=0, pass 0): x bit for
bit, y (mask) and offset_db. Writes only aggregate counts and max abs diffs (no subject ids); per
night details go to the job log.

    python z3_input_parity.py --v1-loader <path>/clean_cache_5e2f1c2.py \
        --v1-root <cache-root>/v1 --v2-root <cache-root>/v2 \
        --out z3_input_parity.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from physioex.data.cache_v2 import readonly_v1_cache
from physioex.data.cache_v2.api import open_cache, resample_night

from physioex_zoo import data as zd

MODS = ("EEG", "EOG", "EMG")
MASS = [f"mass_ss0{i}" for i in range(1, 6)]
SHHS = "shhs_visit1"


def pick_nights(v2_root):
    """[(dataset, subject)]: deterministic, chosen before any comparison."""
    out = []
    for ds in MASS:
        c = open_cache(ds, root=v2_root)
        out.append((ds, c.subjects[len(c.subjects) // 2]))
    c = open_cache(SHHS, root=v2_root)
    n = len(c.subjects)
    sh = [c.subjects[(2 * k + 1) * n // 10] for k in range(5)]
    files = {s: c.entry(s)["channels"].get("EEG", {}).get("file", "") for s in sh}
    if not any(".001." in f for f in files.values()):
        later = [
            s
            for s in c.subjects
            if ".001." in c.entry(s)["channels"].get("EEG", {}).get("file", "")
        ]
        if later:
            sh[-1] = later[len(later) // 2]
    out += [(SHHS, s) for s in sh]
    return out


def eq_items(a, b):
    """(x equal, y equal, off equal, max |x diff|)."""
    xa, ya, oa = a
    xb, yb, ob = b
    same_shape = xa.shape == xb.shape
    dx = float((xa - xb).abs().max()) if same_shape and xa.numel() else float("inf")
    return (
        same_shape and torch.equal(xa, xb),
        torch.equal(ya, yb),
        torch.equal(oa, ob),
        dx if same_shape else float("inf"),
    )


def compare(v1_ds, v2_ds, tag, log):
    r = {
        "n_v1": len(v1_ds),
        "n_v2": len(v2_ds),
        "x_equal": 0,
        "y_equal": 0,
        "off_equal": 0,
        "max_abs_diff": 0.0,
    }
    if len(v1_ds) != len(v2_ds) or getattr(v1_ds, "windows", None) != getattr(
        v2_ds, "windows", None
    ):
        log(f"  {tag}: windows differ ({len(v1_ds)} vs {len(v2_ds)})")
        r["max_abs_diff"] = float("inf")
        return r
    first_bad = None
    for i in range(len(v1_ds)):
        torch.manual_seed(i)
        a = v1_ds[i]
        torch.manual_seed(i)
        b = v2_ds[i]
        ex, ey, eo, dx = eq_items(a, b)
        r["x_equal"] += ex
        r["y_equal"] += ey
        r["off_equal"] += eo
        r["max_abs_diff"] = max(r["max_abs_diff"], dx)
        if not (ex and ey and eo) and first_bad is None:
            first_bad = i
    if first_bad is not None:
        log(f"  {tag}: first mismatch at index {first_bad}")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1-loader", required=True)
    ap.add_argument("--v1-root", required=True)
    ap.add_argument("--v2-root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    log = lambda s: print(s, flush=True)  # noqa: E731

    spec = importlib.util.spec_from_file_location("clean_cache_v1", a.v1_loader)
    v1 = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = v1  # dataclasses look the module up while it executes
    spec.loader.exec_module(v1)

    nights = pick_nights(a.v2_root)
    groups = {
        "mass": [n for n in nights if n[0] in MASS],
        "shhs1": [n for n in nights if n[0] == SHHS],
    }
    report = {
        "v1_loader": "physioex 5e2f1c2 physioex/data/clean_cache.py",
        "v2_profile": "clean",
        "seq_len": 21,
        "random_offset_seq_len": 20,
        "datasets": {},
        "resample_night_vs_to_100hz": {},
    }
    all_equal = True
    v1_stat = {}
    with readonly_v1_cache():
        for g, lst in groups.items():
            report["datasets"][g] = {}
            for m in MODS:
                agg = {
                    "nights": 0,
                    "nights_equal": 0,
                    "epochs": 0,
                    "masked_epochs": 0,
                    "seq": {
                        "n": 0,
                        "x_equal": 0,
                        "y_equal": 0,
                        "off_equal": 0,
                        "max_abs_diff": 0.0,
                    },
                    "rand_seq": {
                        "n": 0,
                        "x_equal": 0,
                        "y_equal": 0,
                        "off_equal": 0,
                        "max_abs_diff": 0.0,
                    },
                    "offset_db": None,
                    "failures": 0,
                }
                n1s, n2s = [], []
                for k, (ds, subj) in enumerate(lst):
                    tag = f"{g}[{k}] {m}"
                    for p in (Path(a.v1_root) / ds / "signals" / subj).glob(
                        f"{m}_clean_*/*/signal.npy"
                    ):
                        st = p.stat()
                        v1_stat[str(p)] = (st.st_size, st.st_mtime_ns)
                    n1, w1 = v1.load_night(Path(a.v1_root), ds, subj, m)
                    n2, w2 = zd.load_night(ds, subj, m, root=a.v2_root)
                    agg["nights"] += 1
                    if n1 is None or n2 is None:
                        log(f"  {tag}: FAIL v1={w1} v2={w2}")
                        agg["failures"] += 1
                        all_equal = False
                        continue
                    same = (
                        n1.x.shape == n2.x.shape
                        and n1.x.dtype == n2.x.dtype
                        and np.array_equal(
                            np.asarray(n1.x).view(np.uint8), np.asarray(n2.x).view(np.uint8)
                        )
                        and np.array_equal(n1.y, n2.y)
                        and n1.y.dtype == n2.y.dtype
                        and n1.offset_db == n2.offset_db
                        and n1.fs == n2.fs
                    )
                    ydiff = int((n1.y != n2.y).sum()) if n1.y.shape == n2.y.shape else "shape"
                    log(
                        f"  {tag}: v1 {n1.x.shape} {n1.x.dtype} v2 {n2.x.shape} {n2.x.dtype} "
                        f"fs {n1.fs}/{n2.fs} masked {(n1.y < 0).sum()}/{(n2.y < 0).sum()} "
                        f"y_diff {ydiff} "
                        f"equal {same}"
                    )
                    agg["nights_equal"] += bool(same)
                    agg["epochs"] += len(n2.y)
                    agg["masked_epochs"] += int((n2.y < 0).sum())
                    offs = sorted({round(n2.offset_db, 6)} | set(agg["offset_db"] or []))
                    agg["offset_db"] = offs
                    n1s.append(n1)
                    n2s.append(n2)
                    if m == "EMG" and n2.fs != 100.0:
                        c = open_cache(ds, root=a.v2_root)
                        xr, fs = c.signal(subj, "EMG")
                        full, _ = zd.flat_epochs(np.asarray(xr).astype(np.float32), fs)
                        keep = np.where(~full)[0]
                        xr = np.asarray(xr[keep[0] : keep[-1] + 1])
                        alt = resample_night(xr, fs, 100.0).astype(np.float16)
                        d = np.abs(alt.astype(np.float32) - n2.x.astype(np.float32))
                        rr = report["resample_night_vs_to_100hz"].setdefault(
                            g, {"samples": 0, "differing": 0, "max_abs_diff": 0.0}
                        )
                        rr["samples"] += int(d.size)
                        rr["differing"] += int((d > 0).sum())
                        rr["max_abs_diff"] = max(rr["max_abs_diff"], float(d.max()))
                for name, mk1, mk2 in (
                    (
                        "seq",
                        lambda ns: v1.SequenceDataset(ns, 21),
                        lambda ns: zd.SequenceDataset(ns, 21),
                    ),
                    (
                        "rand_seq",
                        lambda ns: v1.RandomOffsetSequences(ns, 20, max_shift=0),
                        lambda ns: zd.RandomOffsetSequences(ns, 20, max_shift=0),
                    ),
                ):
                    r = compare(mk1(n1s), mk2(n2s), f"{g} {m} {name}", log)
                    s = agg[name]
                    s["n"] = r["n_v2"]
                    for f in ("x_equal", "y_equal", "off_equal"):
                        s[f] = r[f]
                    s["max_abs_diff"] = r["max_abs_diff"]
                    ok = (
                        r["n_v1"] == r["n_v2"] > 0
                        and r["x_equal"] == r["y_equal"] == r["off_equal"] == r["n_v2"]
                        and r["max_abs_diff"] == 0.0
                    )
                    all_equal &= ok
                ok = agg["nights"] == 5 and agg["nights_equal"] == 5 and agg["failures"] == 0
                all_equal &= ok
                report["datasets"][g][m] = agg
                log(f"{g} {m}: {json.dumps(agg)}")
    changed = 0
    for p, st in v1_stat.items():
        s2 = os.stat(p)
        changed += (s2.st_size, s2.st_mtime_ns) != st
    report["v1_files_checked"] = len(v1_stat)
    report["v1_files_changed"] = changed
    all_equal &= changed == 0 and len(v1_stat) > 0
    report["all_equal"] = bool(all_equal)
    Path(a.out).write_text(json.dumps(report, indent=2) + "\n")
    log(f"all_equal {all_equal}")
    return 0 if all_equal else 1


if __name__ == "__main__":
    sys.exit(main())
