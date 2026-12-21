# zoo/mass/lstm-mlstm

`mass/lstm-mlstm-s42`: lstm epoch encoder, mlstm sequence encoder, trained on MASS SS01-SS05 (seed 42).

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/mass/lstm-mlstm")
```

## Model

| field | value |
|---|---|
| epoch encoder | `lstm` |
| sequence encoder | `mlstm` |
| modalities | EEG, EOG, EMG (100 Hz, 30-s epochs) |
| sequence length | 20 epochs |
| published stages | EEG, EOG, EMG, S2_F, S3_F (default `S3_F`) |
| fusion points / hook | F / `identity` |
| trainable parameters (S3_F) | 8,768,612 |
| cache profile | `clean` |
| physioex | >= 2.2.0 |
| weights | `xmai-lab/physioex-zoo` `mass/lstm-mlstm-s42/` at `a589b783fb` |

## Test results (held-out subjects of the training set)

| κ | accuracy | macro-F1 | epochs |
|---|---|---|---|
| 0.813 | 0.870 | 0.827 | 40,069 |

Per dataset κ: mass_ss01 0.788, mass_ss02 0.820, mass_ss03 0.787, mass_ss04 0.844, mass_ss05 0.818.

## Evaluation-only cohorts (never seen in training)

| cohort | nights | κ | accuracy | macro-F1 |
|---|---|---|---|---|
| CCSHS (NSRR) | 300 | 0.769 | 0.836 | 0.779 |
| DCSM | 255 | 0.697 | 0.791 | 0.697 |
| DREAMS | 18 | 0.543 | 0.742 | 0.634 |
| HMC (PhysioNet) | 151 | 0.559 | 0.672 | 0.617 |
| HomePAP (NSRR) | 233 | 0.703 | 0.786 | 0.733 |

Aggregate values over all nights of each cohort. Results on the Alzheimer, Parkinson and LSEC cohorts are not published.

## Data and attribution

Trained on data used under the terms of its provider; the weights are published under the MIT licence and contain no data from the training set. Users of these weights must cite the training dataset (see {doc}`../DATA`).
