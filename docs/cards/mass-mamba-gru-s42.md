# zoo/mass/mamba-gru

`mass/mamba-gru-s42`: mamba epoch encoder, gru sequence encoder, trained on MASS SS01-SS05 (seed 42).

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/mass/mamba-gru")
```

## Model

| field | value |
|---|---|
| epoch encoder | `mamba` |
| sequence encoder | `gru` |
| modalities | EEG, EOG, EMG (100 Hz, 30-s epochs) |
| sequence length | 20 epochs |
| published stages | EEG, EOG, EMG, S2_F, S3_F (default `S3_F`) |
| fusion points / hook | F / `identity` |
| trainable parameters (S3_F) | 4,125,476 |
| cache profile | `clean` |
| physioex | >= 2.2.0 |
| weights | `xmai-lab/physioex-zoo` `mass/mamba-gru-s42/` at `a589b783fb` |

## Test results (held-out subjects of the training set)

| κ | accuracy | macro-F1 | epochs |
|---|---|---|---|
| 0.822 | 0.877 | 0.832 | 40,069 |

Per dataset κ: mass_ss01 0.797, mass_ss02 0.832, mass_ss03 0.800, mass_ss04 0.851, mass_ss05 0.826.

## Evaluation-only cohorts (never seen in training)

| cohort | nights | κ | accuracy | macro-F1 |
|---|---|---|---|---|
| CCSHS (NSRR) | 300 | 0.773 | 0.839 | 0.781 |
| DCSM | 255 | 0.703 | 0.795 | 0.692 |
| DREAMS | 18 | 0.548 | 0.761 | 0.656 |
| HMC (PhysioNet) | 151 | 0.524 | 0.640 | 0.593 |
| HomePAP (NSRR) | 233 | 0.715 | 0.793 | 0.748 |

Aggregate values over all nights of each cohort. Results on the Alzheimer, Parkinson and LSEC cohorts are not published.

## Data and attribution

Trained on data used under the terms of its provider; the weights are published under the MIT licence and contain no data from the training set. Users of these weights must cite the training dataset (see {doc}`../DATA`).
