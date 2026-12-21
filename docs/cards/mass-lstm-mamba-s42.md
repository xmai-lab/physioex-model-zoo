# zoo/mass/lstm-mamba

`mass/lstm-mamba-s42`: lstm epoch encoder, mamba sequence encoder, trained on MASS SS01-SS05 (seed 42).

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/mass/lstm-mamba")
```

## Model

| field | value |
|---|---|
| epoch encoder | `lstm` |
| sequence encoder | `mamba` |
| modalities | EEG, EOG, EMG (100 Hz, 30-s epochs) |
| sequence length | 20 epochs |
| published stages | EEG, EOG, EMG, S2_F, S3_F (default `S3_F`) |
| fusion points / hook | F / `identity` |
| trainable parameters (S3_F) | 4,255,652 |
| cache profile | `clean` |
| physioex | >= 2.2.0 |
| weights | `xmai-lab/physioex-zoo` `mass/lstm-mamba-s42/` at `a589b783fb` |

## Test results (held-out subjects of the training set)

| κ | accuracy | macro-F1 | epochs |
|---|---|---|---|
| 0.821 | 0.876 | 0.832 | 40,069 |

Per dataset κ: mass_ss01 0.787, mass_ss02 0.829, mass_ss03 0.796, mass_ss04 0.857, mass_ss05 0.832.

## Evaluation-only cohorts (never seen in training)

| cohort | nights | κ | accuracy | macro-F1 |
|---|---|---|---|---|
| CCSHS (NSRR) | 300 | 0.777 | 0.842 | 0.784 |
| DCSM | 255 | 0.701 | 0.794 | 0.700 |
| DREAMS | 18 | 0.604 | 0.791 | 0.707 |
| HMC (PhysioNet) | 151 | 0.536 | 0.654 | 0.599 |
| HomePAP (NSRR) | 233 | 0.706 | 0.787 | 0.737 |

Aggregate values over all nights of each cohort. Results on the Alzheimer, Parkinson and LSEC cohorts are not published.

## Data and attribution

Trained on data used under the terms of its provider; the weights are published under the MIT licence and contain no data from the training set. Users of these weights must cite the training dataset (see {doc}`../DATA`).
