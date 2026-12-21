"""Write src/physioex_zoo/registry/configs/<trainset>/<member>.json (physioex ModelConfig, C4).

One config per member of members.yaml, describing its S3_F model:

- ``model_class`` = ``physioex_zoo.registry:make_model``, ``model_kwargs`` from members.yaml;
- ``input_spec`` = ``registry.input_spec(member)``;
- ``cache_spec`` = ``channel_spec`` hashes of EEG/EOG/EMG on the training cache, computed with
  ``physioex.data.cache_v2.channel_spec`` from the provenance in
  ``registry/training_caches.json`` (the NightCleaner is rebuilt from this physioex and must match
  the stored ``cleaner_spec``, as in ``physioex.data.cache_v2.reindex``); every training dataset of
  a trainset must give the same hash;
- ``hf_revision`` = the pinned revision; ``extra`` = a whitelist of run.json fields (no paths,
  hosts or job ids).

The run.json files are not in the public weights repo. They come from the staging folder
(``--root``, layout of the HF repo) or, by default, from the maintainers' dev repo
(``--runs-repo``, needs access). The configs point to the public repo at :data:`PINNED`; the
weights are byte-identical in both repos. Every stage's ``config.pipe`` must equal the
training caches' ``pipe_hash``. Nothing is written to the HF repo.

    python scripts/make_configs.py                    # write configs
    python scripts/make_configs.py --check            # compare with the committed configs
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from physioex_zoo import registry  # noqa: E402
from physioex_zoo.pretrained import PINNED, STAGES  # noqa: E402

REG = ROOT / "src" / "physioex_zoo" / "registry"
OUT = REG / "configs"
CACHES = REG / "training_caches.json"
EXTRA_KEYS = ("issue", "git_sha", "config_hash")  # top-level run.json fields kept in extra
EXTRA_CFG_KEYS = ("seed", "datasets", "pipe", "stage", "arch")  # run.json config fields kept


def channel_specs(caches: dict, channels=("EEG", "EOG", "EMG")) -> dict:
    """{trainset: {channel: hash}}; refuses training datasets that disagree."""
    from physioex.data.cache_v2.channel_spec import cleaner_params, compute_channel_spec
    from physioex.data.cache_v2.reindex import find_night_cleaner

    out = {}
    for trainset, datasets in caches["trainsets"].items():
        specs = {}
        for ds in datasets:
            prov = caches["provenance"][ds]
            cleaner = find_night_cleaner({"dataset": ds, "provenance": prov})
            cs = compute_channel_spec(ds, channels, prov, cleaner_params=cleaner_params(cleaner))
            specs[ds] = {c: cs[c] for c in channels}
        uniq = {json.dumps(v, sort_keys=True) for v in specs.values()}
        if len(uniq) != 1:
            raise SystemExit(f"{trainset}: training datasets disagree on channel_spec: {specs}")
        out[trainset] = next(iter(specs.values()))
    return out


# Dev repo holding the run.json files (maintainers only) and the revision they were read at.
RUNS_REPO = "xmai-lab/sleep-model-zoo"
RUNS_REVISION = "12695636e4393f7bad5462c23983910bfc6e8925"


def run_json(member: str, stage: str, root: Path | None, runs_repo: str, runs_rev: str) -> dict:
    rel = f"{registry.members()[member]['hf_path']}/{stage}/run.json"
    if root is not None:
        return json.loads((root / rel).read_text())
    from huggingface_hub import hf_hub_download

    return json.loads(Path(hf_hub_download(runs_repo, rel, revision=runs_rev)).read_text())


def make(
    root: Path | None, revision: str, runs_repo: str = RUNS_REPO, runs_rev: str = RUNS_REVISION
) -> dict:
    from physioex.models.checkpoint import ModelConfig

    caches = json.loads(CACHES.read_text())
    specs = channel_specs(caches)
    pipes = {p["pipe_hash"] for p in caches["provenance"].values()}
    out = {}
    for member, m in registry.members().items():
        runs = {s: run_json(member, s, root, runs_repo, runs_rev) for s in m["stages"]}
        assert set(runs) == set(STAGES), (member, sorted(runs))
        for s, r in runs.items():
            if r["config"].get("pipe") not in pipes:
                raise SystemExit(f"{member}/{s}: pipe {r['config'].get('pipe')} not in {pipes}")
        s3 = runs["S3_F"]
        extra = {
            "member": member,
            "trainset": m["trainset"],
            "hf_repo": registry.hf_repo(),
            "hf_path": m["hf_path"],
            "stages": list(m["stages"]),
            "training_cache_profile": "clean",
            "run": {k: s3[k] for k in EXTRA_KEYS if k in s3}
            | {k: s3["config"][k] for k in EXTRA_CFG_KEYS if k in s3["config"]},
        }
        cfg = ModelConfig(
            model_class="physioex_zoo.registry:make_model",
            model_kwargs=registry.model_kwargs(member),
            input_spec=registry.input_spec(member),
            cache_spec={c: specs[m["trainset"]][c] for c in m["modalities"]},
            physioex_min="2.2.0",
            hf_revision=revision,
            extra=extra,
        )
        out[member] = cfg.to_json() + "\n"
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=None, help="staging folder (HF layout)")
    ap.add_argument("--revision", default=PINNED, help="public weights revision written")
    ap.add_argument("--runs-repo", default=RUNS_REPO, help="HF repo with the run.json files")
    ap.add_argument("--runs-revision", default=RUNS_REVISION)
    ap.add_argument("--check", action="store_true", help="compare, do not write")
    a = ap.parse_args()
    configs = make(a.root, a.revision, a.runs_repo, a.runs_revision)
    bad = 0
    for member, text in configs.items():
        path = OUT / f"{member}.json"
        if a.check:
            if not path.exists() or path.read_text() != text:
                print(f"DIFFERS: {member}")
                bad += 1
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
    print(f"{len(configs)} configs, {bad} differ" if a.check else f"wrote {len(configs)} configs")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
