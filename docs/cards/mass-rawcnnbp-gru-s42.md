# zoo/mass/rawcnnbp-gru

`mass/rawcnnbp-gru-s42`: rawcnnbp epoch encoder, gru sequence encoder, trained on MASS SS01-SS05 (seed 42).

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/mass/rawcnnbp-gru")
```

## Model

| field | value |
|---|---|
| epoch encoder | `rawcnnbp` |
| sequence encoder | `gru` |
| modalities | EEG, EOG, EMG (100 Hz, 30-s epochs) |
| sequence length | 20 epochs |
| published stages | EEG, EOG, EMG, S2_F, S3_F (default `S3_F`) |
| fusion points / hook | F / `identity` |
| trainable parameters (S3_F) | 9,529,292 |
| cache profile | `clean` |
| physioex | >= 2.2.0 |
| weights | `xmai-lab/physioex-zoo` `mass/rawcnnbp-gru-s42/` at `a589b783fb` |

## Test results (held-out subjects of the training set)

| κ | accuracy | macro-F1 | epochs |
|---|---|---|---|
| 0.806 | 0.866 | 0.813 | 40,069 |

Per dataset κ: mass_ss01 0.774, mass_ss02 0.808, mass_ss03 0.780, mass_ss04 0.834, mass_ss05 0.826.

## Evaluation-only cohorts (never seen in training)

| cohort | nights | κ | accuracy | macro-F1 |
|---|---|---|---|---|
| CCSHS (NSRR) | 300 | 0.713 | 0.795 | 0.731 |
| DCSM | 255 | 0.646 | 0.754 | 0.655 |
| DREAMS | 18 | 0.564 | 0.772 | 0.673 |
| HMC (PhysioNet) | 151 | 0.524 | 0.645 | 0.589 |
| HomePAP (NSRR) | 233 | 0.668 | 0.762 | 0.697 |

Aggregate values over all nights of each cohort. Results on the Alzheimer, Parkinson and LSEC cohorts are not published.

## Data and attribution

Trained on data used under the terms of its provider; the weights are published under the MIT licence and contain no data from the training set. Users of these weights must cite the training dataset (see {doc}`../DATA`).
