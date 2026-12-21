"""Model registry exposed to physioex through the ``physioex.models`` entry point (C3).

``physioex_zoo/registry/members.yaml`` (package data) lists the published members, one per
``<trainset>/<epoch>-<seq>-s<seed>``.
physioex sees them under the plugin ``zoo`` as ``zoo/<trainset>/<epoch>-<seq>`` (the keys of
``entries()`` are ``<trainset>/<epoch>-<seq>``). ``build(name)`` constructs the S3_F model
(``MultiChannelNet`` of three ``ZooChannel`` branches) without weights;
``ModelEntry.from_pretrained`` loads the published weights (:mod:`physioex_zoo.pretrained`).
Per member, ``configs/<trainset>/<member>.json`` (package data) is its physioex ``ModelConfig``.
"""

from __future__ import annotations

import functools
import warnings
from importlib import resources
from typing import Any

import yaml

MEMBERS_FILE = "members.yaml"  # package data of physioex_zoo.registry, shipped in the wheel
PLUGIN = "zoo"
N_CLASSES = 5


@functools.lru_cache(maxsize=1)
def _load() -> dict[str, Any]:
    return yaml.safe_load(resources.files(__name__).joinpath(MEMBERS_FILE).read_text())


def members() -> dict[str, dict[str, Any]]:
    """``{"<trainset>/<epoch>-<seq>-s<seed>": entry}`` as written in ``members.yaml``."""
    return dict(_load()["members"])


def hf_repo() -> str:
    return _load()["hf_repo"]


def model_name(member: str) -> str:
    """``mass/lstm-gru-s42`` -> ``mass/lstm-gru`` (the physioex model name inside the plugin)."""
    m = members()[member]
    return f"{m['trainset']}/{m['epoch']}-{m['seq']}"


def resolve_member(name: str) -> str:
    """Member key of ``zoo/mass/lstm-gru``, ``mass/lstm-gru`` or ``mass/lstm-gru-s42``."""
    if name.startswith(PLUGIN + "/"):
        name = name[len(PLUGIN) + 1 :]
    ms = members()
    if name in ms:
        return name
    hits = [k for k in ms if model_name(k) == name]
    if len(hits) != 1:
        raise KeyError(f"{name!r}: {'ambiguous ' + str(hits) if hits else 'no such zoo member'}")
    return hits[0]


def input_spec(name: str):
    from physioex.models.protocol import InputSpec

    m = members()[resolve_member(name)]
    mods = tuple(m["modalities"])
    return InputSpec(
        channels=mods, fs={c: 100.0 for c in mods}, seq_len=m["seq_len"], needs_offset_db=True
    )


def make_model(
    modalities,
    epoch: str,
    seq: str,
    dropout: float = 0.0,
    points=(),
    hook: str = "identity",
    seq_len: int = 20,
    stage: str = "S3_F",
):
    """Untrained model from JSON kwargs (the ``model_class`` of the shipped ``config.json``).

    ``stage`` ``S3_F`` / ``S2_F``: ``MultiChannelNet`` of one ``ZooChannel`` per modality, built in
    the construction order of training. ``stage`` ``EEG`` / ``EOG`` / ``EMG``: that branch alone.
    """
    from physioex_zoo.channel import ZooChannel
    from physioex_zoo.fusion import MultiChannelNet

    if stage in modalities:
        model = ZooChannel(stage, epoch, seq, dropout=dropout)
    elif stage in ("S2_F", "S3_F"):
        branches = {c: ZooChannel(c, epoch, seq, dropout=dropout) for c in modalities}
        model = MultiChannelNet(branches, points=points, hook=hook, n_classes=N_CLASSES)
    else:
        raise ValueError(f"stage {stage!r}: expected one of {[*modalities, 'S2_F', 'S3_F']}")
    model.seq_len = seq_len
    return model


def model_kwargs(name: str) -> dict[str, Any]:
    """JSON kwargs of :func:`make_model` for the S3_F model of member ``name``."""
    m = members()[resolve_member(name)]
    kw = m["model"]
    return {
        "modalities": list(m["modalities"]),
        "epoch": m["epoch"],
        "seq": m["seq"],
        "dropout": kw["dropout"],
        "points": list(kw["points"]),
        "hook": kw["hook"],
        "seq_len": m["seq_len"],
        "stage": "S3_F",
    }


def build(name: str, stage: str = "S3_F"):
    """Model of member ``name`` at ``stage`` (default S3_F), untrained."""
    return make_model(**{**model_kwargs(name), "stage": stage})


def _from_pretrained(member: str, device: str = "cpu", **kw):
    from physioex_zoo.pretrained import from_pretrained

    return from_pretrained(member, device=device, **kw)


#: Licence of the published member weights (reports/licence_review.md, decision 2026-12-21).
WEIGHTS_LICENSE = "MIT"


def entries() -> dict[str, Any]:
    """``{"<trainset>/<epoch>-<seq>": ModelEntry}`` for the ``physioex.models`` entry point."""
    from physioex.models.registry import ModelEntry

    out = {}
    for member, m in members().items():
        name = model_name(member)
        out[name] = ModelEntry(
            name=name,
            build=functools.partial(build, member),
            from_pretrained=functools.partial(_from_pretrained, member),
            input_spec=input_spec(member),
            source=f"hf: {hf_repo()}/{m['hf_path']}/S3_F",
            card_url=f"https://huggingface.co/{hf_repo()}",
            n_classes=N_CLASSES,
            reference=f"physioex-zoo member {member} (S3_F)",
            license=WEIGHTS_LICENSE,
        )
    out.update(_foundation_entries())
    return out


def _foundation_entries() -> dict[str, Any]:
    """``fm/<name>`` entries of :mod:`physioex_zoo.foundation`; ``{}`` with a warning on failure.

    A broken foundation module must never drop the published members from the plugin.
    """
    try:
        from physioex_zoo.foundation.registry import entries as fm_entries

        return fm_entries()
    except Exception as exc:  # noqa: BLE001
        warnings.warn(
            f"physioex_zoo: foundation entries skipped: {type(exc).__name__}: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return {}
