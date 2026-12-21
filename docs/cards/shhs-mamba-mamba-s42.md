# zoo/shhs/mamba-mamba

`shhs/mamba-mamba-s42`: mamba epoch encoder, mamba sequence encoder, trained on SHHS visit 1 (seed 42).

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/shhs/mamba-mamba")
```

## Model

| field | value |
|---|---|
| epoch encoder | `mamba` |
| sequence encoder | `mamba` |
| modalities | EEG, EOG, EMG (100 Hz, 30-s epochs) |
| sequence length | 21 epochs |
| published stages | EEG, EOG, EMG, S2_F, S3_F (default `S3_F`) |
| fusion points / hook | F / `identity` |
| trainable parameters (S3_F) | 6,027,044 |
| cache profile | `clean` |
| physioex | >= 2.2.0 |
| weights | `xmai-lab/physioex-zoo` `shhs/mamba-mamba-s42/` at `a589b783fb` |

## Test results (held-out subjects of the training set)

| κ | accuracy | macro-F1 | epochs |
|---|---|---|---|
| 0.825 | 0.876 | 0.805 | 1,407,487 |

Per dataset κ: shhs_visit1 0.825.

## Evaluation-only cohorts (never seen in training)

| cohort | nights | κ | accuracy | macro-F1 |
|---|---|---|---|---|
| CCSHS (NSRR) | 300 | 0.823 | 0.874 | 0.819 |
| DCSM | 255 | 0.800 | 0.863 | 0.759 |
| DREAMS | 18 | 0.355 | 0.562 | 0.605 |
| HMC (PhysioNet) | 151 | 0.696 | 0.772 | 0.701 |
| HomePAP (NSRR) | 233 | 0.629 | 0.725 | 0.660 |

Aggregate values over all nights of each cohort. Results on the Alzheimer, Parkinson and LSEC cohorts are not published.

## Data and attribution

Trained on data used under the terms of its provider; the weights are published under the MIT licence and contain no data from the training set. Users of these weights must cite the training dataset (see {doc}`../DATA`).
