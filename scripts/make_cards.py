"""Generate the model cards and the grid page of the docs from members.yaml, configs and metrics.

Two steps:

1. ``--fetch`` reads the published metrics from the HF repo at the pinned revision (one
   ``snapshot_download`` of ``*/eval/indomain/*.json`` and ``*/eval/eval_only/*.json``) and
   writes the aggregates to ``docs/_data/cards.json``: the test κ / accuracy / macro-F1 of the
   pooled in-domain confusion matrices (the held-out test subjects; equal to the training run's
   test metrics) and, per evaluation-only cohort, κ / accuracy / macro-F1 and the night count.
   Nothing else is kept (no per-night values, hosts, paths or subject ids).
2. Without ``--fetch`` the pages are rendered from that JSON (offline): ``docs/cards/*.md`` and
   ``docs/grid.md``, and ``docs/foundation.md`` from
   ``physioex_zoo.foundation.registry``. ``--check`` renders in memory and fails if a committed
   page differs.

The weights repo is public and downloads anonymously. The Sphinx build never runs this script:
the pages are committed.

    uv run python scripts/make_cards.py --fetch   # anonymous download
    uv run python scripts/make_cards.py --check
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from physioex_zoo import registry  # noqa: E402
from physioex_zoo.pretrained import PINNED, config_path  # noqa: E402

DATA = ROOT / "docs" / "_data" / "cards.json"
CARDS = ROOT / "docs" / "cards"
GRID = ROOT / "docs" / "grid.md"
FOUNDATION = ROOT / "docs" / "foundation.md"

# Evaluation-only cohorts shown in the cards. Results on the Alzheimer, Parkinson and LSEC
# cohorts are not published, so they are left out.
COHORTS = {
    "ccshs": "CCSHS (NSRR)",
    "hpap": "HomePAP (NSRR)",
    "hmc": "HMC (PhysioNet)",
    "dcsm": "DCSM",
    "dreams": "DREAMS",
}
WITHHELD = ("alzheimers_*", "parkinsons_*", "lsec")
TRAINSETS = {"mass": "MASS SS01-SS05", "shhs": "SHHS visit 1"}
METRICS = ("kappa", "acc", "macro_f1")


def _agg(d: dict) -> dict:
    return {k: round(float(d[k]), 4) for k in METRICS}


def _from_confusion(c: list[list[int]]) -> dict:
    """κ, accuracy and macro-F1 of a pooled confusion matrix (rows: true, columns: predicted)."""
    n = sum(map(sum, c))
    k = len(c)
    rows = [sum(r) for r in c]
    cols = [sum(c[i][j] for i in range(k)) for j in range(k)]
    po = sum(c[i][i] for i in range(k)) / n
    pe = sum(rows[i] * cols[i] for i in range(k)) / n**2
    f1 = [2 * c[i][i] / (rows[i] + cols[i]) if rows[i] + cols[i] else 0.0 for i in range(k)]
    return {"kappa": (po - pe) / (1 - pe), "acc": po, "macro_f1": sum(f1) / k}


def fetch(revision: str) -> dict:
    """Aggregates from the public repo: ``eval/indomain`` (the held-out test subjects of each
    training dataset, pooled into the test row) and ``eval/eval_only``. The trainable-parameter
    count is not in the public repo: it is kept from the committed ``cards.json``."""
    from huggingface_hub import snapshot_download

    local = Path(
        snapshot_download(
            registry.hf_repo(),
            revision=revision,
            allow_patterns=["*/eval/indomain/*.json", "*/eval/eval_only/*.json"],
        )
    )
    old = json.loads(DATA.read_text())["members"] if DATA.is_file() else {}
    out = {"hf_repo": registry.hf_repo(), "revision": revision, "members": {}}
    for member in sorted(registry.members()):
        name = member.split("/")[1]
        k = None
        pooled: list[list[int]] = []
        n_epochs = 0
        per_ds = {}
        for f in sorted((local / member / "eval" / "indomain").glob("*.json")):
            m = json.loads(f.read_text())["models"][name]
            c = m["confusion"]
            k = len(c)
            if pooled:
                c = [
                    [a + b for a, b in zip(r, q, strict=True)]
                    for r, q in zip(pooled, c, strict=True)
                ]
            pooled = c
            n_epochs += int(m["n_epochs"])
            per_ds[f.stem] = round(float(m["kappa"]), 4)
        if k is None:
            raise SystemExit(f"{member}: no eval/indomain files at {revision}")
        rec = {
            "test": {**_agg(_from_confusion(pooled)), "n_epochs": n_epochs},
            "test_per_dataset": per_ds,
            "n_trainable": old.get(member, {}).get("n_trainable"),
            "eval_only": {},
        }
        for cohort in COHORTS:
            f = local / member / "eval" / "eval_only" / f"{cohort}.json"
            if not f.is_file():
                continue
            ev = json.loads(f.read_text())
            m = ev["models"][name]
            rec["eval_only"][cohort] = {**_agg(m), "nights": int(ev["used"])}
        out["members"][member] = rec
    return out


def _f(x) -> str:
    return "–" if x is None else f"{x:.3f}"


def card(member: str, rec: dict, revision: str, hf_repo: str) -> str:
    m = registry.members()[member]
    cfg = json.loads((ROOT / "src/physioex_zoo/registry" / config_path(member)).read_text())
    trainset, short = member.split("/")
    zoo_name = "zoo/" + registry.model_name(member)
    t = rec["test"]
    lines = [
        f"# {zoo_name}",
        "",
        f"`{member}`: {m['epoch']} epoch encoder, {m['seq']} sequence encoder, trained on "
        f"{TRAINSETS.get(trainset, trainset)} (seed {m['seed']}).",
        "",
        "```python",
        "from physioex.models import load_from_pretrained",
        "",
        f'model = load_from_pretrained("{zoo_name}")',
        "```",
        "",
        "## Model",
        "",
        "| field | value |",
        "|---|---|",
        f"| epoch encoder | `{m['epoch']}` |",
        f"| sequence encoder | `{m['seq']}` |",
        f"| modalities | {', '.join(m['modalities'])} (100 Hz, 30-s epochs) |",
        f"| sequence length | {m['seq_len']} epochs |",
        f"| published stages | {', '.join(m['stages'])} (default `S3_F`) |",
        f"| fusion points / hook | {', '.join(m['model']['points'])} / `{m['model']['hook']}` |",
    ]
    if rec.get("n_trainable"):
        lines.append(f"| trainable parameters (S3_F) | {rec['n_trainable']:,} |")
    spec = cfg["input_spec"]
    lines += [
        f"| cache profile | `{spec['cache_profile']}` |",
        f"| physioex | >= {cfg['physioex_min']} |",
        f"| weights | `{hf_repo}` `{m['hf_path']}/` at `{revision[:10]}` |",
        "",
        "## Test results (held-out subjects of the training set)",
        "",
        "| κ | accuracy | macro-F1 | epochs |",
        "|---|---|---|---|",
        f"| {_f(t['kappa'])} | {_f(t['acc'])} | {_f(t['macro_f1'])} | {t['n_epochs']:,} |",
        "",
    ]
    if rec["test_per_dataset"]:
        lines += [
            "Per dataset κ: "
            + ", ".join(f"{ds} {_f(k)}" for ds, k in rec["test_per_dataset"].items())
            + ".",
            "",
        ]
    lines += [
        "## Evaluation-only cohorts (never seen in training)",
        "",
    ]
    if rec["eval_only"]:
        lines += ["| cohort | nights | κ | accuracy | macro-F1 |", "|---|---|---|---|---|"]
        for c, e in rec["eval_only"].items():
            lines.append(
                f"| {COHORTS[c]} | {e['nights']} | {_f(e['kappa'])} | {_f(e['acc'])} "
                f"| {_f(e['macro_f1'])} |"
            )
        lines.append("")
    lines += [
        "Aggregate values over all nights of each cohort. Results on the Alzheimer, Parkinson "
        "and LSEC cohorts are not published.",
        "",
        "## Data and attribution",
        "",
        "Trained on data used under the terms of its provider; the weights are published under "
        "the MIT licence and contain no data from the training set. Users of these weights must "
        "cite the training dataset (see {doc}`../DATA`).",
        "",
    ]
    return "\n".join(lines)


def grid(data: dict) -> str:
    members = registry.members()
    epochs = sorted({m["epoch"] for m in members.values()})
    seqs = sorted({m["seq"] for m in members.values()})
    lines = [
        "# The grid",
        "",
        "Each member pairs an epoch encoder (rows: one 30-s epoch to a feature vector) with a "
        "sequence encoder (columns: context over the "
        "sequence of epochs). Cells give the test κ of the published `S3_F` model on held-out "
        "subjects of its training set and link to the model card; `–` means not published.",
        "",
    ]
    for ts in sorted({m["trainset"] for m in members.values()}):
        lines += [
            f"## {TRAINSETS.get(ts, ts)} (`zoo/{ts}/...`)",
            "",
            "| epoch \\ sequence | " + " | ".join(f"`{s}`" for s in seqs) + " |",
            "|---|" + "---|" * len(seqs),
        ]
        for e in epochs:
            row = []
            for s in seqs:
                hit = [
                    k
                    for k, m in members.items()
                    if (m["trainset"], m["epoch"], m["seq"]) == (ts, e, s)
                ]
                if hit:
                    k = data["members"][hit[0]]["test"]["kappa"]
                    row.append(f"[{_f(k)}](cards/{hit[0].replace('/', '-')}.md)")
                else:
                    row.append("–")
            lines.append(f"| `{e}` | " + " | ".join(row) + " |")
        lines.append("")
    return "\n".join(lines)


def index(data: dict) -> str:
    members = registry.members()
    lines = [
        "# Model cards",
        "",
        "Generated by `scripts/make_cards.py` from `members.yaml`, the model configs and the "
        f"published metrics (`{data['hf_repo']}` at `{data['revision'][:10]}`).",
        "",
        "| model | epoch | sequence | test κ | test acc | test macro-F1 |",
        "|---|---|---|---|---|---|",
    ]
    for k in sorted(members):
        t = data["members"][k]["test"]
        lines.append(
            f"| [zoo/{registry.model_name(k)}]({k.replace('/', '-')}.md) | `{members[k]['epoch']}` "
            f"| `{members[k]['seq']}` | {_f(t['kappa'])} | {_f(t['acc'])} | {_f(t['macro_f1'])} |"
        )
    lines += ["", "```{toctree}", ":hidden:", ""]
    lines += [k.replace("/", "-") for k in sorted(members)]
    lines += ["```", ""]
    return "\n".join(lines)


def foundation() -> str:
    from physioex_zoo.foundation.registry import (
        EEG_1020,
        FMS,
        PROFILE,
        encoder_class,
        source_string,
    )

    lines = [
        "# Foundation encoders",
        "",
        "Pretrained EEG foundation models, registered as `zoo/fm/<name>` and installed with",
        "`pip install 'physioex-zoo[foundation]'`. They are frozen encoders without a",
        "sleep-staging head: they map multichannel EEG epochs to embeddings.",
        "",
        "The zoo does **not** re-host their weights. Each encoder downloads them from its authors'",
        "own source at a pinned revision, and prints and logs the licence of origin when loaded.",
        "That licence, not the zoo's MIT licence, governs the weights.",
        "",
        "```python",
        "from physioex.models import load_from_pretrained",
        "",
        'enc = load_from_pretrained("zoo/fm/cbramod")  # prints the original licence',
        "```",
        "",
        f"Input: cache v2 profile `{PROFILE}`, EEG sites {', '.join(EEG_1020)}, resampled to each",
        "model's native rate (`physioex_zoo.foundation.eeg_multi_windows`).",
        "",
        "## Licence of origin",
        "",
        "| model | reference | native rate | licence of origin | pinned source | card |",
        "|---|---|---|---|---|---|",
    ]
    for n, sp in FMS.items():
        fs = getattr(encoder_class(n), "NATIVE_FS", None)
        kind, _, rest = source_string(n).partition(": ")
        if kind == "url":
            src = f"[url]({rest.split()[0]})"
        else:
            repo, _, rev = rest.rpartition("@")
            src = f"{kind} `{repo.removeprefix('https://github.com/')}` @ `{rev[:10]}`"
        lines.append(
            f"| `zoo/fm/{n}` | {sp.reference} | {'–' if fs is None else f'{fs:g} Hz'} "
            f"| {sp.license} | {src} | [card]({sp.card_url}) |"
        )
    lines += [
        "",
        "Licences were read from each source at the pinned revision; `NOASSERTION` / "
        "`unspecified` means the source declares none. Check the original terms before any use "
        "beyond research.",
        "",
    ]
    return "\n".join(lines)


def render(data: dict) -> dict[Path, str]:
    pages = {GRID: grid(data), CARDS / "index.md": index(data), FOUNDATION: foundation()}
    for k, rec in data["members"].items():
        pages[CARDS / f"{k.replace('/', '-')}.md"] = card(k, rec, data["revision"], data["hf_repo"])
    return pages


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fetch", action="store_true", help="read metrics from HF")
    ap.add_argument("--revision", default=PINNED)
    ap.add_argument("--check", action="store_true", help="compare, do not write")
    a = ap.parse_args()
    if a.fetch:
        data = fetch(a.revision)
        DATA.parent.mkdir(parents=True, exist_ok=True)
        DATA.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    data = json.loads(DATA.read_text())
    missing = sorted(set(registry.members()) - set(data["members"]))
    if missing:
        print(f"no metrics for {missing}", file=sys.stderr)
        return 1
    pages = render(data)
    if a.check:
        bad = [
            str(p.relative_to(ROOT))
            for p, s in pages.items()
            if not p.is_file() or p.read_text() != s
        ]
        stale = sorted(str(p.relative_to(ROOT)) for p in CARDS.glob("*.md") if p not in pages)
        if bad or stale:
            print(f"out of date: {bad} stale: {stale}", file=sys.stderr)
            return 1
        print(f"{len(pages)} pages up to date")
        return 0
    CARDS.mkdir(parents=True, exist_ok=True)
    for p, s in pages.items():
        p.write_text(s)
    print(f"wrote {len(pages)} pages")
    return 0


if __name__ == "__main__":
    sys.exit(main())
