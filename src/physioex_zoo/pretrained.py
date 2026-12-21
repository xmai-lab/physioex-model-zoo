"""Published zoo weights, loaded by name (C4).

The weights live in the Hugging Face repo ``xmai-lab/physioex-zoo``
(``<trainset>/<member>/{EEG,EOG,EMG,S2_F,S3_F}/best.pt``), pinned to :data:`PINNED`.
Each member ships a physioex :class:`~physioex.models.checkpoint.ModelConfig` as package data
(``physioex_zoo/registry/configs/<trainset>/<member>.json``): model factory and kwargs, input spec,
per-channel recipe hashes of the training cache (``cache_spec``) and the weights revision.

    from physioex.models import load_from_pretrained
    model = load_from_pretrained("zoo/mass/lstm-gru")          # eval-mode MultiChannelNet (S3_F)

    from physioex_zoo.pretrained import from_pretrained
    eeg = from_pretrained("mass/lstm-gru", stage="EEG")         # single-channel ZooChannel
    model = from_pretrained("mass/lstm-gru", cache=open_cache("hmc"))  # refuses a foreign recipe
"""

from __future__ import annotations

import dataclasses
import json
from importlib import resources
from typing import Any

import torch

from physioex_zoo import registry

__all__ = ["PINNED", "STAGES", "config_path", "from_pretrained", "load_config"]

#: Revision (commit) of ``xmai-lab/physioex-zoo`` the shipped configs were made for.
PINNED = "a589b783fb1db127a673c8d67e649637d6a54db7"
STAGES = ("EEG", "EOG", "EMG", "S2_F", "S3_F")
CONFIG_DIR = "configs"


def config_path(name: str) -> str:
    """Package-relative path of member ``name``'s config (``configs/mass/lstm-gru-s42.json``)."""
    return f"{CONFIG_DIR}/{registry.resolve_member(name)}.json"


def load_config(name: str, stage: str = "S3_F"):
    """physioex ``ModelConfig`` of member ``name`` at ``stage``.

    The shipped config describes S3_F. For a branch stage (``EEG``/``EOG``/``EMG``) the
    ``input_spec`` and ``cache_spec`` keep only that channel; ``S2_F`` reads the same channels as
    S3_F.
    """
    from physioex.models.checkpoint import ModelConfig

    if stage not in STAGES:
        raise ValueError(f"stage {stage!r}: expected one of {STAGES}")
    text = resources.files(registry).joinpath(config_path(name)).read_text()
    cfg = ModelConfig.from_json(text)
    if stage == "S3_F":
        return cfg
    kwargs = {**cfg.model_kwargs, "stage": stage}
    if stage == "S2_F":
        return dataclasses.replace(cfg, model_kwargs=kwargs)
    if stage not in cfg.input_spec.channels:
        raise ValueError(f"{name}: stage {stage!r} is not a modality of this member")
    spec = cfg.input_spec
    branch_spec = dataclasses.replace(
        spec, channels=(stage,), fs={stage: spec.fs[stage]} if spec.fs else spec.fs
    )
    return dataclasses.replace(
        cfg,
        model_kwargs=kwargs,
        input_spec=branch_spec,
        cache_spec={stage: cfg.cache_spec[stage]},
    )


def from_pretrained(
    name: str,
    stage: str = "S3_F",
    revision: str | None = None,
    device: str = "cpu",
    cache: Any = None,
):
    """Trained zoo model ``name`` at ``stage``, in eval mode on ``device``.

    Args:
        name: ``zoo/mass/lstm-gru``, ``mass/lstm-gru`` or ``mass/lstm-gru-s42``.
        stage: ``S3_F`` (default, ``MultiChannelNet``), ``S2_F``, or a branch
            ``EEG``/``EOG``/``EMG`` (single-channel ``ZooChannel``).
        revision: HF revision of the weights (default: the config's ``hf_revision``,
            i.e. :data:`PINNED`).
        device: torch device.
        cache: optional cache v2 (``CacheV2``, profile folder or ``index.json`` dict). When given,
            :func:`physioex.models.checkpoint.check_cache_compat` runs first and raises
            ``CacheCompatError`` if the cache's channel recipes differ from the training cache's.
    """
    from huggingface_hub import hf_hub_download
    from physioex.models.checkpoint import check_cache_compat

    member = registry.resolve_member(name)
    cfg = load_config(member, stage)
    if cache is not None:
        check_cache_compat(cfg, cache)
    path = hf_hub_download(
        repo_id=registry.hf_repo(),
        filename=f"{registry.members()[member]['hf_path']}/{stage}/best.pt",
        revision=revision or cfg.hf_revision or PINNED,
    )
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = cfg.build()
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def config_dict(name: str) -> dict[str, Any]:
    """Raw JSON of the shipped config (for inspection)."""
    return json.loads(resources.files(registry).joinpath(config_path(name)).read_text())
