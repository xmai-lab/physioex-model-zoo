"""Z5: test kappa of published zoo members on cache v2 vs their published S3_F run.json (#12).

Per member: S3_F weights (``from_pretrained``), the in-domain test split of its trainset
(MASS fold 0 or SHHS-1), cache v2 clean profiles, :func:`physioex_zoo.evaluate.voting_eval` with
L = the member's seq_len, all modalities, fused head. Writes ``<out>/members/<trainset>__<member>.json``
(metrics, published reference, deltas; no subject ids). Members already done are skipped, and the
loop stops before ``--max-minutes`` so a job never runs past its limit.

    python z5_kappa_parity.py --members mass/lstm-gru-s42 ... --v2-root <cache>/v2 --out <run folder>
    python z5_kappa_parity.py --aggregate <run folder> --report reports/parity/z5_kappa_parity.json \
        --doc docs/parity.md
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WITHHELD = ("alzheimers_", "parkinsons_", "lsec")
GATE = 0.002
TEST_SPLIT = {"mass": "mass_fold0", "shhs": "shhs1"}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_test_nights(trainset, v2_root, workers):
    from physioex.data.cache_v2.api import open_cache

    from physioex_zoo.data import load_split
    from physioex_zoo.evaluate import load_multinight

    nights, skipped, expected = [], {}, 0
    for ds, parts in load_split(TEST_SPLIT[trainset]).items():
        c = open_cache(ds, profile="clean", root=v2_root)
        subs = parts["test"]
        expected += len(subs)
        with ThreadPoolExecutor(workers) as ex:
            for nt, why in ex.map(lambda s: load_multinight(ds, s, cache=c), subs):
                if nt is None:
                    k = why.split(":")[0]
                    skipped[k] = skipped.get(k, 0) + 1
                else:
                    nights.append(nt)
    log(f"{trainset}: {len(nights)}/{expected} test nights, skipped {skipped}")
    return nights, skipped, expected


def published(member):
    from huggingface_hub import hf_hub_download

    from physioex_zoo import registry
    from physioex_zoo.pretrained import PINNED

    p = hf_hub_download(
        registry.hf_repo(),
        f"{registry.members()[member]['hf_path']}/S3_F/run.json",
        revision=PINNED,
    )
    run = json.loads(Path(p).read_text())
    t = run["final"]["test"]
    return {
        "kappa": t["kappa"],
        "acc": t["acc"],
        "macro_f1": t["macro_f1"],
        "n_epochs": t.get("n_epochs"),
        "per_dataset_nights": {k: v.get("nights") for k, v in t.get("per_dataset", {}).items()},
    }


def run_members(args, members=None, subdir="members"):
    import torch

    from physioex_zoo import registry
    from physioex_zoo.evaluate import voting_eval
    from physioex_zoo.pretrained import from_pretrained

    out = Path(args.out) / subdir
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    members = [registry.resolve_member(m) for m in (args.members if members is None else members)]
    cache = {}
    per_member_min = 0.0
    for member in members:
        f = out / f"{member.replace('/', '__')}.json"
        if f.exists():
            log(f"{member}: done already")
            continue
        elapsed = (time.time() - t0) / 60
        if elapsed + 1.2 * per_member_min > args.max_minutes:
            log(f"stop: {elapsed:.1f} min used, next member needs ~{per_member_min:.1f}")
            break
        info = registry.members()[member]
        ts = info["trainset"]
        if ts not in cache:
            cache = {ts: load_test_nights(ts, args.v2_root, args.workers)}
        nights, skipped, expected = cache[ts]
        t1 = time.time()
        model = from_pretrained(member, device=dev)
        res = voting_eval(model, nights, L=int(info["seq_len"]), bs=args.bs)
        ref = published(member)
        rec = {
            "member": member,
            "trainset": ts,
            "seq_len": int(info["seq_len"]),
            "bs": args.bs,
            "test_split": TEST_SPLIT[ts],
            "nights_expected": expected,
            "nights_loaded": len(nights),
            "nights_evaluated": res["nights"],
            "skipped": skipped,
            "v2": {k: res[k] for k in ("kappa", "acc", "macro_f1", "n_epochs")},
            "v2_per_dataset": res["per_dataset"],
            "published": ref,
            "delta_kappa": res["kappa"] - ref["kappa"],
            "delta_acc": res["acc"] - ref["acc"],
            "delta_macro_f1": res["macro_f1"] - ref["macro_f1"],
            "delta_n_epochs": None
            if ref["n_epochs"] is None
            else res["n_epochs"] - ref["n_epochs"],
            "minutes": (time.time() - t1) / 60,
        }
        f.write_text(json.dumps(rec, indent=2) + "\n")
        per_member_min = max(per_member_min, rec["minutes"])
        log(
            f"{member}: kappa {res['kappa']:.4f} (pub {ref['kappa']:.4f}, d {rec['delta_kappa']:+.4f}), "
            f"epochs {res['n_epochs']} (pub {ref['n_epochs']}), {rec['minutes']:.1f} min"
        )
        del model
        torch.cuda.empty_cache()


def run_spot(args):
    """Eval-only cohorts (outside the gate): every subject of each cohort the member was published on."""
    import torch
    from huggingface_hub import HfApi, hf_hub_download

    from physioex_zoo import registry
    from physioex_zoo.evaluate import load_multinights, voting_eval
    from physioex_zoo.pretrained import PINNED, from_pretrained

    out = Path(args.out) / "spot"
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    members = [registry.resolve_member(m) for m in args.spot]
    refs = {}
    for member in members:
        hp = registry.members()[member]["hf_path"]
        files = (
            [
                f
                for f in HfApi().list_repo_files(registry.hf_repo(), revision=PINNED)
                if f.startswith(f"{hp}/eval/eval_only/") and f.endswith(".json")
            ]
            if not args.spot_files
            else [
                l.strip()
                for l in Path(args.spot_files).read_text().splitlines()
                if l.startswith(f"{hp}/")
            ]
        )
        for f in files:
            d = json.loads(
                Path(hf_hub_download(registry.hf_repo(), f, revision=PINNED)).read_text()
            )
            refs.setdefault(d["dataset"], {})[member] = (d, next(iter(d["models"].values())))
    for cohort, per in sorted(refs.items()):
        try:
            nights, skipped = load_multinights(cohort, root=args.v2_root, log=log)
        except Exception as e:  # cohort missing from cache v2
            log(f"{cohort}: not loadable ({type(e).__name__}: {e})")
            for member in per:
                (out / f"{member.replace('/', '__')}__{cohort}.json").write_text(
                    json.dumps({"member": member, "cohort": cohort, "error": type(e).__name__})
                    + "\n"
                )
            continue
        for member, (d, ref) in per.items():
            model = from_pretrained(member, device=dev)
            res = voting_eval(
                model, nights, L=int(registry.members()[member]["seq_len"]), bs=args.bs
            )
            rec = {
                "member": member,
                "cohort": cohort,
                "nights_published": d["used"],
                "nights_v2": res["nights"],
                "skipped_v2": skipped,
                "published": {k: ref[k] for k in ("kappa", "acc", "macro_f1", "n_epochs")},
                "v2": {k: res[k] for k in ("kappa", "acc", "macro_f1", "n_epochs")},
                "delta_kappa": res["kappa"] - ref["kappa"],
                "delta_n_epochs": res["n_epochs"] - ref["n_epochs"],
            }
            (out / f"{member.replace('/', '__')}__{cohort}.json").write_text(
                json.dumps(rec, indent=2) + "\n"
            )
            log(
                f"spot {member} {cohort}: kappa {res['kappa']:.4f} (pub {ref['kappa']:.4f}), "
                f"nights {res['nights']}/{d['used']}, d_epochs {rec['delta_n_epochs']}"
            )
            del model
            torch.cuda.empty_cache()


def aggregate(args):
    run = Path(args.aggregate)
    recs = sorted(
        (json.loads(p.read_text()) for p in (run / "members").glob("*.json")),
        key=lambda r: r["member"],
    )
    keep = (
        "member",
        "trainset",
        "seq_len",
        "bs",
        "test_split",
        "nights_expected",
        "nights_evaluated",
        "delta_kappa",
        "delta_acc",
        "delta_macro_f1",
        "delta_n_epochs",
    )
    members = [
        {
            **{k: r[k] for k in keep},
            "published": {k: r["published"][k] for k in ("kappa", "acc", "macro_f1", "n_epochs")},
            "v2": r["v2"],
        }
        for r in recs
    ]
    worst = max(members, key=lambda m: abs(m["delta_kappa"]))
    meta = json.loads((run / "run.json").read_text()) if (run / "run.json").exists() else {}
    by = {m["member"]: m for m in members}
    recheck = []
    for p in sorted((run / "recheck").glob("*.json")):
        r = json.loads(p.read_text())
        first = by.get(r["member"], {})
        recheck.append(
            {
                "member": r["member"],
                "bs": r["bs"],
                "kappa": r["v2"]["kappa"],
                "kappa_unbatched": first.get("v2", {}).get("kappa"),
                "identical": first.get("v2") == r["v2"],
            }
        )
    spot = []
    for p in sorted((run / "spot").glob("*.json")):
        r = json.loads(p.read_text())
        # Results on these cohorts are not published.
        if r["cohort"].startswith(WITHHELD):
            continue
        spot.append(
            {
                k: r.get(k)
                for k in (
                    "member",
                    "cohort",
                    "error",
                    "nights_published",
                    "nights_v2",
                    "delta_kappa",
                    "delta_n_epochs",
                )
            }
            | (
                {"kappa_published": r["published"]["kappa"], "kappa_v2": r["v2"]["kappa"]}
                if "v2" in r
                else {}
            )
        )
    rep = {
        "issue": "xmai-lab/physioex-model-zoo#12",
        "protocol": "voting_eval, L = seq_len offsets, logits averaged per epoch, all modalities, fused head",
        "data": "cache v2 clean profile, physioex_zoo.evaluate.load_multinight (v1 multimodal semantics)",
        "reference": "published test kappa of each member (final.test of its training run; equal to the pooled in-domain evaluation in xmai-lab/physioex-zoo)",
        "gate": f"|delta_kappa| <= {GATE}",
        "commit": meta.get("commit"),
        "n_members": len(members),
        "n_pass": sum(abs(m["delta_kappa"]) <= GATE for m in members),
        "max_abs_delta_kappa": abs(worst["delta_kappa"]),
        "worst_member": worst["member"],
        "complete": len(members) == 44
        and all(
            m["nights_evaluated"] == m["nights_expected"] and m["delta_n_epochs"] == 0
            for m in members
        ),
        "batched_recheck": recheck,
        "spot_check_outside_gate": spot,
        "members": members,
    }
    Path(args.report).write_text(json.dumps(rep, indent=2) + "\n")
    lines = [
        "# Parity: published test kappa on cache v2 (Z5, #12)",
        "",
        "Every published member (S3_F) evaluated with `physioex_zoo.evaluate.voting_eval` on the cache v2",
        "clean profiles, against `final.test` of its published `S3_F/run.json` (HF revision pinned in",
        "`physioex_zoo.pretrained.PINNED`). Test sets: MASS fold 0 (`splits/mass_fold0.json`) and SHHS-1",
        "(`splits/shhs1.json`). Gate: |Δκ| ≤ 0.002 for every member.",
        "",
        f"Result: {rep['n_pass']}/{rep['n_members']} members pass; max |Δκ| = "
        f"{rep['max_abs_delta_kappa']:.5f} ({rep['worst_member']}).",
        "",
        "| member | nights | published κ | v2 κ | Δκ | Δacc | Δmacro-F1 | Δepochs |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in members:
        lines.append(
            f"| {m['member']} | {m['nights_evaluated']} | {m['published']['kappa']:.4f} | "
            f"{m['v2']['kappa']:.4f} | {m['delta_kappa']:+.5f} | {m['delta_acc']:+.5f} | "
            f"{m['delta_macro_f1']:+.5f} | {m['delta_n_epochs']} |"
        )
    lines += [
        "",
        f"Complete (44 members, every test night, same scored epochs): {rep['complete']}.",
        "",
        "Batched re-run (same windows, batched across the L offsets) of a member done unbatched: "
        + ", ".join(
            f"{r['member']} κ {r['kappa']:.5f} vs {r['kappa_unbatched']:.5f}, identical metrics "
            f"{r['identical']}"
            for r in recheck
        )
        + ".",
        "",
        "## Spot check, eval-only cohorts (outside the gate)",
        "",
        "| member | cohort | nights pub / v2 | published κ | v2 κ | Δκ | Δepochs |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r in spot:
        if r.get("error"):
            lines.append(
                f"| {r['member']} | {r['cohort']} | not in cache v2 ({r['error']}) | | | | |"
            )
        else:
            lines.append(
                f"| {r['member']} | {r['cohort']} | {r['nights_published']} / {r['nights_v2']} | "
                f"{r['kappa_published']:.4f} | {r['kappa_v2']:.4f} | {r['delta_kappa']:+.5f} | "
                f"{r['delta_n_epochs']} |"
            )
    lines += [
        "",
        "Aggregate table: `reports/parity/z5_kappa_parity.json`. Reproduce with",
        "`scripts/cluster/z5_kappa_parity.py` (job script `scripts/cluster/z5_kappa_parity.sbatch`).",
        "",
    ]
    Path(args.doc).write_text("\n".join(lines))
    print(f"{rep['n_pass']}/{rep['n_members']} pass, max |dk| {rep['max_abs_delta_kappa']:.5f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", nargs="*", default=[])
    ap.add_argument("--v2-root", default=os.environ.get("PHYSIOEX_CACHE_DIR", "") + "/v2")
    ap.add_argument("--out")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-minutes", type=float, default=50.0)
    ap.add_argument(
        "--recheck", nargs="*", default=[], help="done members re-run into <out>/recheck"
    )
    ap.add_argument("--spot", nargs="*", default=[], help="members for the eval-only spot check")
    ap.add_argument(
        "--spot-files", help="optional list of eval_only json paths (skips the repo listing)"
    )
    ap.add_argument("--aggregate")
    ap.add_argument("--report")
    ap.add_argument("--doc")
    args = ap.parse_args()
    if args.aggregate:
        aggregate(args)
    else:
        log(f"host {socket.gethostname()}, {len(args.members)} members, bs {args.bs}")
        if args.recheck:
            run_members(args, args.recheck, "recheck")
        if args.members:
            run_members(args)
        if args.spot:
            run_spot(args)
        log("DONE")


if __name__ == "__main__":
    main()
