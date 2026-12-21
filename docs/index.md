# physioex-zoo

```{image} _static/logo/logo.svg
:alt: physioex model zoo logo
:width: 220px
:align: right
```

Pretrained sleep-staging models for [physioex](https://guidogagl.github.io/physioex/), registered
through physioex's plugin entry points and loadable by name:

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/mass/lstm-gru")
```

## Design rule

**physioex owns the signal, the zoo owns the model.** physioex reads, cleans, resamples and caches
the recordings (cache v2) and defines the model contracts (`ModelConfig`, `stage()`, LRP adapters).
The zoo ships architectures, configs and pointers to the published weights, and nothing about the
data: no recordings, no subject lists, no preprocessing of its own beyond the v1-compatible input
transform it checks against physioex's cache. A zoo model declares the cache recipe it was trained
on (`cache_spec`) and refuses a cache built differently.

The zoo holds 44 members: a grid of epoch encoders × sequence encoders trained on MASS and on SHHS.
Each has a [model card](cards/index.md) with its test and evaluation-only results.

```{toctree}
:maxdepth: 1
:caption: Getting started

installation
quickstart
```

```{toctree}
:maxdepth: 1
:caption: Models

grid
cards/index
recipes
foundation
parity
```

```{toctree}
:maxdepth: 1
:caption: Reference

licences
DATA
api
changelog
```
