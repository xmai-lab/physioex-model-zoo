<p align="center"><img src="docs/_static/logo/logo.png" alt="physioex model zoo" width="320"></p>

[![CI](https://github.com/xmai-lab/physioex-model-zoo/actions/workflows/ci.yml/badge.svg)](https://github.com/xmai-lab/physioex-model-zoo/actions/workflows/ci.yml)
[![Docs](https://github.com/xmai-lab/physioex-model-zoo/actions/workflows/docs.yml/badge.svg)](https://xmai-lab.github.io/physioex-model-zoo/)

# physioex-zoo

`physioex-zoo` is the model zoo of [physioex](https://github.com/guidogagl/physioex): a collection of
pretrained sleep-staging networks, each published with its weights, its training configuration and its
evaluation numbers. The zoo plugs into physioex through Python entry points (`physioex.models` and
`physioex.lrp_adapters`), so once installed its models can be loaded by name from physioex, fine-tuned on
new data and explained with physioex's LRP tools. The zoo ships code and metadata only; weights are
downloaded from the Hugging Face Hub on first use.

> Status: `1.0.0`. The registry lists the published members (`src/physioex_zoo/registry/members.yaml`).
> The weights repo `xmai-lab/physioex-zoo` is public under the MIT licence and downloads
> anonymously (licence review in `reports/licence_review.md`).

## Install

```bash
pip install physioex-zoo   # from PyPI once 1.0.0 is published (needs physioex>=2.2 from PyPI)
pip install "physioex-zoo @ git+https://github.com/xmai-lab/physioex-model-zoo"
```

For development (CPU-only torch):

```bash
uv sync
uv run pytest
```

## Quick start

Models are named `zoo/<trainset>/<epoch>-<seq>` (for example `zoo/mass/lstm-gru`, `zoo/shhs/lstm-gru`).

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/mass/lstm-gru")  # eval-mode MultiChannelNet (S3_F), on CPU
x = {
    m: eeg_eog_emg[m] for m in ("EEG", "EOG", "EMG")
}  # each (batch, 20, 3000), 100 Hz, cache v2 "clean"
logits = model(x)[0]  # (batch, 20, 5)
```

Other stages and the cache check:

```python
from physioex.data.cache_v2 import open_cache
from physioex_zoo.pretrained import from_pretrained, load_config

eeg = from_pretrained("mass/lstm-gru", stage="EEG")  # one branch (ZooChannel); also EOG, EMG, S2_F
model = from_pretrained("mass/lstm-gru", cache=open_cache("hmc"))  # CacheCompatError if a channel
# recipe differs from training
cfg = load_config("mass/lstm-gru")  # physioex ModelConfig: input_spec, cache_spec, hf_revision
```

Weights are pinned to a revision of `xmai-lab/physioex-zoo` (`physioex_zoo.pretrained.PINNED`);
pass `revision=` to override. Each member's `config.json` ships in the package
(`physioex_zoo/registry/configs/<trainset>/<member>.json`, written by `scripts/make_configs.py`).
The cache check needs a cache index with `provenance.channel_spec` (physioex >= 2.2, or
`python -m physioex.data.cache_v2.reindex`).

Command line: `physioex-zoo --version`.

## Documentation

Docs with the model cards, the grid and the data licences: <https://xmai-lab.github.io/physioex-model-zoo/>.
physioex itself: <https://guidogagl.github.io/physioex/>. Build locally with
`uv run --group docs sphinx-build -W -b html docs docs/_build/html`.

Splits of the published members are not in the package: `physioex_zoo.data.load_split("mass_fold0")`
downloads them from the HF repo at a pinned revision (or pass `path=` for a local copy).

## Licence

MIT, as physioex. See [`LICENSE`](LICENSE).
