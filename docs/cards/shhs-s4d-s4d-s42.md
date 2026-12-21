# zoo/shhs/s4d-s4d

`shhs/s4d-s4d-s42`: s4d epoch encoder, s4d sequence encoder, trained on SHHS visit 1 (seed 42).

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/shhs/s4d-s4d")
```

## Model

| field | value |
|---|---|
| epoch encoder | `s4d` |
| sequence encoder | `s4d` |
| modalities | EEG, EOG, EMG (100 Hz, 30-s epochs) |
| sequence length | 21 epochs |
| published stages | EEG, EOG, EMG, S2_F, S3_F (default `S3_F`) |
| fusion points / hook | F / `identity` |
| trainable parameters (S3_F) | 2,024,228 |
| cache profile | `clean` |
| physioex | >= 2.2.0 |
| weights | `xmai-lab/physioex-zoo` `shhs/s4d-s4d-s42/` at `a589b783fb` |

## Test results (held-out subjects of the training set)

| κ | accuracy | macro-F1 | epochs |
|---|---|---|---|
| 0.826 | 0.876 | 0.811 | 1,407,487 |

Per dataset κ: shhs_visit1 0.826.

## Evaluation-only cohorts (never seen in training)

| cohort | nights | κ | accuracy | macro-F1 |
|---|---|---|---|---|
| CCSHS (NSRR) | 300 | 0.809 | 0.862 | 0.811 |
| DCSM | 255 | 0.799 | 0.863 | 0.764 |
| DREAMS | 18 | 0.349 | 0.560 | 0.589 |
| HMC (PhysioNet) | 151 | 0.679 | 0.757 | 0.693 |
| HomePAP (NSRR) | 233 | 0.624 | 0.719 | 0.663 |

Aggregate values over all nights of each cohort. Results on the Alzheimer, Parkinson and LSEC cohorts are not published.

## Data and attribution

Trained on data used under the terms of its provider; the weights are published under the MIT licence and contain no data from the training set. Users of these weights must cite the training dataset (see {doc}`../DATA`).
