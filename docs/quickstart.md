# Quick start

## Load a model by name

Models are named `zoo/<trainset>/<epoch>-<seq>`; see {doc}`grid` for the list.

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/mass/lstm-gru")  # eval-mode MultiChannelNet (S3_F), on CPU
```

The weights are downloaded from the Hugging Face Hub on first use, at the revision pinned in
`physioex_zoo.pretrained.PINNED` (pass `revision=` to override).

## Predict on a cache v2 night

The input is one night of EEG, EOG and EMG from a physioex cache v2 (profile `clean`), cut into
sequences of 20 thirty-second epochs at 100 Hz.

```python
import torch
from physioex_zoo.data import load_night

L = 20  # sequence length of the zoo members
nights = {m: load_night("hmc", "<subject>", m)[0] for m in ("EEG", "EOG", "EMG")}
n = min(len(nt.y) for nt in nights.values()) // L * L
x = {
    m: torch.as_tensor(nt.x[:n], dtype=torch.float32).view(-1, L, 3000) for m, nt in nights.items()
}

with torch.no_grad():
    logits = model(x)[0]  # (n / L, L, 5)
hypnogram = logits.argmax(-1).flatten()  # 0 W, 1 N1, 2 N2, 3 N3, 4 REM
```

`load_night` returns `(None, reason)` when a subject or channel is missing from the cache.

## Check the cache recipe

```python
from physioex.data.cache_v2 import open_cache
from physioex_zoo.pretrained import from_pretrained

model = from_pretrained("mass/lstm-gru", cache=open_cache("hmc"))  # CacheCompatError on mismatch
eeg = from_pretrained("mass/lstm-gru", stage="EEG")  # one single-channel branch
```

## Splits

The train / valid / test subject lists of the published members are not in the package. They are
read from the Hugging Face repo at a pinned revision, or from a local file:

```python
from physioex_zoo.data import load_split

split = load_split("mass_fold0")  # {dataset: {"train", "valid", "test": [...]}}
split = load_split("mass_fold0", path="splits/")  # local copy, no download
```
