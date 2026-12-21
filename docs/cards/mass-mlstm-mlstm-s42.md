# zoo/mass/mlstm-mlstm

`mass/mlstm-mlstm-s42`: mlstm epoch encoder, mlstm sequence encoder, trained on MASS SS01-SS05 (seed 42).

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/mass/mlstm-mlstm")
```

## Model

| field | value |
|---|---|
| epoch encoder | `mlstm` |
| sequence encoder | `mlstm` |
| modalities | EEG, EOG, EMG (100 Hz, 30-s epochs) |
| sequence length | 20 epochs |
| published stages | EEG, EOG, EMG, S2_F, S3_F (default `S3_F`) |
| fusion points / hook | F / `identity` |
| trainable parameters (S3_F) | 15,052,964 |
| cache profile | `clean` |
| physioex | >= 2.2.0 |
| weights | `xmai-lab/physioex-zoo` `mass/mlstm-mlstm-s42/` at `a589b783fb` |

## Test results (held-out subjects of the training set)

| κ | accuracy | macro-F1 | epochs |
|---|---|---|---|
| 0.823 | 0.877 | 0.834 | 40,069 |

Per dataset κ: mass_ss01 0.795, mass_ss02 0.849, mass_ss03 0.802, mass_ss04 0.850, mass_ss05 0.817.

## Evaluation-only cohorts (never seen in training)

| cohort | nights | κ | accuracy | macro-F1 |
|---|---|---|---|---|
| CCSHS (NSRR) | 300 | 0.788 | 0.850 | 0.790 |
| DCSM | 255 | 0.692 | 0.788 | 0.697 |
| DREAMS | 18 | 0.571 | 0.774 | 0.707 |
| HMC (PhysioNet) | 151 | 0.558 | 0.670 | 0.620 |
| HomePAP (NSRR) | 233 | 0.720 | 0.797 | 0.750 |

Aggregate values over all nights of each cohort. Results on the Alzheimer, Parkinson and LSEC cohorts are not published.

## Data and attribution

Trained on data used under the terms of its provider; the weights are published under the MIT licence and contain no data from the training set. Users of these weights must cite the training dataset (see {doc}`../DATA`).
