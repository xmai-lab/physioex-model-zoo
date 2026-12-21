"""Foundation-model entries ``fm/<name>`` of the ``zoo`` plugin (resolve as ``zoo/fm/<name>``).

Weights are never re-hosted: each entry's ``source`` is the authors' own location at the
revision pinned in :data:`physioex_zoo.foundation.checkpoints.CHECKPOINT_REGISTRY`, and
``license`` is the licence of origin. Loading prints and logs that licence.

Licences were read once from the source at the pinned revision (HF card data, GitHub licence
API) on 2026-12-21; ``NOASSERTION`` / ``unspecified`` means the source declares none.
"""

from __future__ import annotations

import functools
import importlib
import logging
from dataclasses import dataclass

logger = logging.getLogger("physioex_zoo.foundation")

PROFILE = "eeg_multi"
PREFIX = "fm/"

# PSG EEG sites in 10-20 names (the eeg_multi profile names derivations by their active site).
EEG_1020: tuple[str, ...] = ("F3", "F4", "C3", "C4", "O1", "O2")


@dataclass(frozen=True)
class FMSpec:
    name: str
    module: str
    cls: str
    license: str
    card_url: str
    reference: str


FMS: dict[str, FMSpec] = {
    s.name: s
    for s in (
        FMSpec(
            "cbramod",
            "cbramod",
            "CBraModEncoder",
            "BSD-3-Clause",
            "https://huggingface.co/braindecode/cbramod-pretrained",
            "Wang et al., CBraMod, ICLR 2025",
        ),
        FMSpec(
            "bendr",
            "bendr",
            "BENDREncoder",
            "BSD-3-Clause",
            "https://huggingface.co/braindecode/braindecode-bendr",
            "Kostas et al., BENDR, Front. Hum. Neurosci. 2021",
        ),
        FMSpec(
            "labram",
            "labram",
            "LaBraMEncoder",
            "MIT",
            "https://github.com/935963004/LaBraM",
            "Jiang et al., LaBraM, ICLR 2024",
        ),
        FMSpec(
            "biot",
            "biot",
            "BIOTEncoder",
            "MIT",
            "https://github.com/ycq091044/BIOT",
            "Yang et al., BIOT, NeurIPS 2023",
        ),
        FMSpec(
            "sleepfm",
            "sleepfm",
            "SleepFMEncoder",
            "NOASSERTION (see repository LICENSE)",
            "https://github.com/zou-group/sleepfm-clinical",
            "Thapa et al., SleepFM-Clinical",
        ),
        FMSpec(
            "tfc",
            "tfc",
            "TFCEncoder",
            "MIT",
            "https://github.com/mims-harvard/TFC-pretraining",
            "Zhang et al., TF-C, NeurIPS 2022",
        ),
        FMSpec(
            "reve",
            "reve",
            "REVEEncoder",
            "reve-responsible-use-license-v1.0 (positions bank: unspecified)",
            "https://huggingface.co/brain-bzh/reve-base",
            "El Ouahidi et al., REVE",
        ),
        FMSpec(
            "sjepa",
            "sjepa",
            "SJEEncoder",
            "MIT",
            "https://huggingface.co/braindecode/SignalJEPA-pretrained",
            "Guetschel et al., S-JEPA",
        ),
        FMSpec(
            "neurolm",
            "neurolm",
            "NeuroLMEncoder",
            "CC-BY-4.0",
            "https://huggingface.co/Weibang/NeuroLM",
            "Jiang et al., NeuroLM, ICLR 2025",
        ),
    )
}


def encoder_class(name: str):
    s = FMS[name]
    return getattr(importlib.import_module(f"physioex_zoo.foundation.{s.module}"), s.cls)


def source_string(name: str) -> str:
    """``hf: repo@<sha>`` / ``github: url@<sha>`` / ``url: <url>`` of the pinned source."""
    from physioex_zoo.foundation.checkpoints import CHECKPOINT_REGISTRY

    src = CHECKPOINT_REGISTRY[name]
    if src.source_type == "raw_url":
        return "url: " + " ".join(src.raw_urls)
    kind = "github" if src.source_type == "github" else "hf"
    return f"{kind}: {src.repo_id}@{src.revision}"


def license_notice(name: str) -> str:
    s = FMS[name]
    return (
        f"[physioex_zoo] {PREFIX}{name}: weights from {source_string(name)} "
        f"(not re-hosted); original licence: {s.license}; card: {s.card_url}"
    )


def input_spec(name: str):
    from physioex.models.protocol import InputSpec

    fs = float(encoder_class(name).NATIVE_FS)
    return InputSpec(
        channels=EEG_1020, fs={c: fs for c in EEG_1020}, seq_len=None, cache_profile=PROFILE
    )


def build(name: str, in_chan: int = len(EEG_1020), **kw):
    """Encoder with its pretrained weights (FMs are frozen: build == from_pretrained)."""
    return from_pretrained(name, in_chan=in_chan, **kw)


def from_pretrained(name: str, device: str = "cpu", in_chan: int = len(EEG_1020), **kw):
    """Load ``fm/<name>`` from the authors' pinned source; prints and logs the licence."""
    notice = license_notice(name)
    print(notice)
    logger.info(notice)
    kw.setdefault("channel_names", list(EEG_1020[:in_chan]))
    return encoder_class(name)(in_chan=in_chan, **kw).to(device)


def entries() -> dict:
    """``{"fm/<name>": ModelEntry}``; nothing heavy is imported until an entry is used."""
    from physioex.models.registry import ModelEntry

    out = {}
    for name, s in FMS.items():
        key = PREFIX + name
        out[key] = ModelEntry(
            name=key,
            build=functools.partial(build, name),
            from_pretrained=functools.partial(from_pretrained, name),
            input_spec=input_spec(name),
            license=s.license,
            source=source_string(name),
            card_url=s.card_url,
            n_classes=None,
            reference=s.reference,
        )
    return out
