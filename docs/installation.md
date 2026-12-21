# Installation

```bash
pip install physioex-zoo
```

The zoo depends on `physioex>=2.2,<3` from PyPI; pip installs it automatically. From source:

```bash
git clone https://github.com/xmai-lab/physioex-model-zoo
cd physioex-model-zoo
uv sync            # CPU-only torch for development
uv run pytest -q
```

Weights and split files live in the public Hugging Face repo `xmai-lab/physioex-zoo`
(MIT, see {doc}`licences`). They download anonymously on first use; no login is needed.

Optional extras: `physioex-zoo[foundation]` (foundation encoders, see {doc}`foundation`).
