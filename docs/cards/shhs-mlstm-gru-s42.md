# zoo/shhs/mlstm-gru

`shhs/mlstm-gru-s42`: mlstm epoch encoder, gru sequence encoder, trained on SHHS visit 1 (seed 42).

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/shhs/mlstm-gru")
```

## Model

| field | value |
|---|---|
| epoch encoder | `mlstm` |
| sequence encoder | `gru` |
| modalities | EEG, EOG, EMG (100 Hz, 30-s epochs) |
| sequence length | 21 epochs |
| published stages | EEG, EOG, EMG, S2_F, S3_F (default `S3_F`) |
| fusion points / hook | F / `identity` |
| trainable parameters (S3_F) | 8,638,436 |
| cache profile | `clean` |
| physioex | >= 2.2.0 |
| weights | `xmai-lab/physioex-zoo` `shhs/mlstm-gru-s42/` at `a589b783fb` |

## Test results (held-out subjects of the training set)

| κ | accuracy | macro-F1 | epochs |
|---|---|---|---|
| 0.824 | 0.875 | 0.809 | 1,407,487 |

Per dataset κ: shhs_visit1 0.824.

## Evaluation-only cohorts (never seen in training)

| cohort | nights | κ | accuracy | macro-F1 |
|---|---|---|---|---|
| CCSHS (NSRR) | 300 | 0.762 | 0.830 | 0.775 |
| DCSM | 255 | 0.796 | 0.861 | 0.757 |
| DREAMS | 18 | 0.403 | 0.592 | 0.594 |
| HMC (PhysioNet) | 151 | 0.680 | 0.760 | 0.694 |
| HomePAP (NSRR) | 233 | 0.620 | 0.719 | 0.661 |

Aggregate values over all nights of each cohort. Results on the Alzheimer, Parkinson and LSEC cohorts are not published.

## Data and attribution

Trained on data used under the terms of its provider; the weights are published under the MIT licence and contain no data from the training set. Users of these weights must cite the training dataset (see {doc}`../DATA`).
