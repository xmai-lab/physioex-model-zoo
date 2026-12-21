# zoo/mass/patchbp-gru

`mass/patchbp-gru-s42`: patchbp epoch encoder, gru sequence encoder, trained on MASS SS01-SS05 (seed 42).

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/mass/patchbp-gru")
```

## Model

| field | value |
|---|---|
| epoch encoder | `patchbp` |
| sequence encoder | `gru` |
| modalities | EEG, EOG, EMG (100 Hz, 30-s epochs) |
| sequence length | 20 epochs |
| published stages | EEG, EOG, EMG, S2_F, S3_F (default `S3_F`) |
| fusion points / hook | F / `identity` |
| trainable parameters (S3_F) | 5,345,900 |
| cache profile | `clean` |
| physioex | >= 2.2.0 |
| weights | `xmai-lab/physioex-zoo` `mass/patchbp-gru-s42/` at `a589b783fb` |

## Test results (held-out subjects of the training set)

| κ | accuracy | macro-F1 | epochs |
|---|---|---|---|
| 0.803 | 0.864 | 0.807 | 40,069 |

Per dataset κ: mass_ss01 0.768, mass_ss02 0.806, mass_ss03 0.777, mass_ss04 0.836, mass_ss05 0.823.

## Evaluation-only cohorts (never seen in training)

| cohort | nights | κ | accuracy | macro-F1 |
|---|---|---|---|---|
| CCSHS (NSRR) | 300 | 0.716 | 0.797 | 0.721 |
| DCSM | 255 | 0.610 | 0.730 | 0.633 |
| DREAMS | 18 | 0.605 | 0.788 | 0.694 |
| HMC (PhysioNet) | 151 | 0.496 | 0.623 | 0.563 |
| HomePAP (NSRR) | 233 | 0.663 | 0.757 | 0.702 |

Aggregate values over all nights of each cohort. Results on the Alzheimer, Parkinson and LSEC cohorts are not published.

## Data and attribution

Trained on data used under the terms of its provider; the weights are published under the MIT licence and contain no data from the training set. Users of these weights must cite the training dataset (see {doc}`../DATA`).
