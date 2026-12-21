# zoo/mass/tf-gru

`mass/tf-gru-s42`: tf epoch encoder, gru sequence encoder, trained on MASS SS01-SS05 (seed 42).

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/mass/tf-gru")
```

## Model

| field | value |
|---|---|
| epoch encoder | `tf` |
| sequence encoder | `gru` |
| modalities | EEG, EOG, EMG (100 Hz, 30-s epochs) |
| sequence length | 20 epochs |
| published stages | EEG, EOG, EMG, S2_F, S3_F (default `S3_F`) |
| fusion points / hook | F / `identity` |
| trainable parameters (S3_F) | 5,268,716 |
| cache profile | `clean` |
| physioex | >= 2.2.0 |
| weights | `xmai-lab/physioex-zoo` `mass/tf-gru-s42/` at `a589b783fb` |

## Test results (held-out subjects of the training set)

| κ | accuracy | macro-F1 | epochs |
|---|---|---|---|
| 0.815 | 0.872 | 0.827 | 40,069 |

Per dataset κ: mass_ss01 0.782, mass_ss02 0.828, mass_ss03 0.794, mass_ss04 0.846, mass_ss05 0.820.

## Evaluation-only cohorts (never seen in training)

| cohort | nights | κ | accuracy | macro-F1 |
|---|---|---|---|---|
| CCSHS (NSRR) | 300 | 0.769 | 0.836 | 0.778 |
| DCSM | 255 | 0.659 | 0.762 | 0.679 |
| DREAMS | 18 | 0.561 | 0.749 | 0.645 |
| HMC (PhysioNet) | 151 | 0.535 | 0.652 | 0.605 |
| HomePAP (NSRR) | 233 | 0.706 | 0.787 | 0.741 |

Aggregate values over all nights of each cohort. Results on the Alzheimer, Parkinson and LSEC cohorts are not published.

## Data and attribution

Trained on data used under the terms of its provider; the weights are published under the MIT licence and contain no data from the training set. Users of these weights must cite the training dataset (see {doc}`../DATA`).
