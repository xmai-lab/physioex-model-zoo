# zoo/shhs/tf-tf

`shhs/tf-tf-s42`: tf epoch encoder, tf sequence encoder, trained on SHHS visit 1 (seed 42).

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/shhs/tf-tf")
```

## Model

| field | value |
|---|---|
| epoch encoder | `tf` |
| sequence encoder | `tf` |
| modalities | EEG, EOG, EMG (100 Hz, 30-s epochs) |
| sequence length | 21 epochs |
| published stages | EEG, EOG, EMG, S2_F, S3_F (default `S3_F`) |
| fusion points / hook | F / `identity` |
| trainable parameters (S3_F) | 8,329,964 |
| cache profile | `clean` |
| physioex | >= 2.2.0 |
| weights | `xmai-lab/physioex-zoo` `shhs/tf-tf-s42/` at `a589b783fb` |

## Test results (held-out subjects of the training set)

| κ | accuracy | macro-F1 | epochs |
|---|---|---|---|
| 0.826 | 0.876 | 0.811 | 1,407,487 |

Per dataset κ: shhs_visit1 0.826.

## Evaluation-only cohorts (never seen in training)

| cohort | nights | κ | accuracy | macro-F1 |
|---|---|---|---|---|
| CCSHS (NSRR) | 300 | 0.723 | 0.801 | 0.747 |
| DCSM | 255 | 0.756 | 0.838 | 0.733 |
| DREAMS | 18 | 0.385 | 0.583 | 0.590 |
| HMC (PhysioNet) | 151 | 0.585 | 0.683 | 0.630 |
| HomePAP (NSRR) | 233 | 0.598 | 0.702 | 0.652 |

Aggregate values over all nights of each cohort. Results on the Alzheimer, Parkinson and LSEC cohorts are not published.

## Data and attribution

Trained on data used under the terms of its provider; the weights are published under the MIT licence and contain no data from the training set. Users of these weights must cite the training dataset (see {doc}`../DATA`).
