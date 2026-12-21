# zoo/shhs/s4d-tf

`shhs/s4d-tf-s42`: s4d epoch encoder, tf sequence encoder, trained on SHHS visit 1 (seed 42).

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/shhs/s4d-tf")
```

## Model

| field | value |
|---|---|
| epoch encoder | `s4d` |
| sequence encoder | `tf` |
| modalities | EEG, EOG, EMG (100 Hz, 30-s epochs) |
| sequence length | 21 epochs |
| published stages | EEG, EOG, EMG, S2_F, S3_F (default `S3_F`) |
| fusion points / hook | F / `identity` |
| trainable parameters (S3_F) | 5,185,316 |
| cache profile | `clean` |
| physioex | >= 2.2.0 |
| weights | `xmai-lab/physioex-zoo` `shhs/s4d-tf-s42/` at `a589b783fb` |

## Test results (held-out subjects of the training set)

| κ | accuracy | macro-F1 | epochs |
|---|---|---|---|
| 0.824 | 0.876 | 0.799 | 1,407,487 |

Per dataset κ: shhs_visit1 0.824.

## Evaluation-only cohorts (never seen in training)

| cohort | nights | κ | accuracy | macro-F1 |
|---|---|---|---|---|
| CCSHS (NSRR) | 300 | 0.781 | 0.844 | 0.778 |
| DCSM | 255 | 0.805 | 0.868 | 0.752 |
| DREAMS | 18 | 0.386 | 0.589 | 0.598 |
| HMC (PhysioNet) | 151 | 0.686 | 0.765 | 0.689 |
| HomePAP (NSRR) | 233 | 0.642 | 0.736 | 0.666 |

Aggregate values over all nights of each cohort. Results on the Alzheimer, Parkinson and LSEC cohorts are not published.

## Data and attribution

Trained on data used under the terms of its provider; the weights are published under the MIT licence and contain no data from the training set. Users of these weights must cite the training dataset (see {doc}`../DATA`).
