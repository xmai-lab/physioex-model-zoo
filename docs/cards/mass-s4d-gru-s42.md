# zoo/mass/s4d-gru

`mass/s4d-gru-s42`: s4d epoch encoder, gru sequence encoder, trained on MASS SS01-SS05 (seed 42).

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/mass/s4d-gru")
```

## Model

| field | value |
|---|---|
| epoch encoder | `s4d` |
| sequence encoder | `gru` |
| modalities | EEG, EOG, EMG (100 Hz, 30-s epochs) |
| sequence length | 20 epochs |
| published stages | EEG, EOG, EMG, S2_F, S3_F (default `S3_F`) |
| fusion points / hook | F / `identity` |
| trainable parameters (S3_F) | 2,124,068 |
| cache profile | `clean` |
| physioex | >= 2.2.0 |
| weights | `xmai-lab/physioex-zoo` `mass/s4d-gru-s42/` at `a589b783fb` |

## Test results (held-out subjects of the training set)

| κ | accuracy | macro-F1 | epochs |
|---|---|---|---|
| 0.819 | 0.875 | 0.831 | 40,069 |

Per dataset κ: mass_ss01 0.794, mass_ss02 0.824, mass_ss03 0.800, mass_ss04 0.845, mass_ss05 0.827.

## Evaluation-only cohorts (never seen in training)

| cohort | nights | κ | accuracy | macro-F1 |
|---|---|---|---|---|
| CCSHS (NSRR) | 300 | 0.777 | 0.842 | 0.785 |
| DCSM | 255 | 0.727 | 0.814 | 0.703 |
| DREAMS | 18 | 0.549 | 0.754 | 0.656 |
| HMC (PhysioNet) | 151 | 0.542 | 0.655 | 0.611 |
| HomePAP (NSRR) | 233 | 0.713 | 0.792 | 0.745 |

Aggregate values over all nights of each cohort. Results on the Alzheimer, Parkinson and LSEC cohorts are not published.

## Data and attribution

Trained on data used under the terms of its provider; the weights are published under the MIT licence and contain no data from the training set. Users of these weights must cite the training dataset (see {doc}`../DATA`).
