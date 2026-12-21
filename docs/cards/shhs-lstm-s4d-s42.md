# zoo/shhs/lstm-s4d

`shhs/lstm-s4d-s42`: lstm epoch encoder, s4d sequence encoder, trained on SHHS visit 1 (seed 42).

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/shhs/lstm-s4d")
```

## Model

| field | value |
|---|---|
| epoch encoder | `lstm` |
| sequence encoder | `s4d` |
| modalities | EEG, EOG, EMG (100 Hz, 30-s epochs) |
| sequence length | 21 epochs |
| published stages | EEG, EOG, EMG, S2_F, S3_F (default `S3_F`) |
| fusion points / hook | F / `identity` |
| trainable parameters (S3_F) | 2,254,244 |
| cache profile | `clean` |
| physioex | >= 2.2.0 |
| weights | `xmai-lab/physioex-zoo` `shhs/lstm-s4d-s42/` at `a589b783fb` |

## Test results (held-out subjects of the training set)

| κ | accuracy | macro-F1 | epochs |
|---|---|---|---|
| 0.821 | 0.873 | 0.804 | 1,407,487 |

Per dataset κ: shhs_visit1 0.821.

## Evaluation-only cohorts (never seen in training)

| cohort | nights | κ | accuracy | macro-F1 |
|---|---|---|---|---|
| CCSHS (NSRR) | 300 | 0.767 | 0.836 | 0.779 |
| DCSM | 255 | 0.793 | 0.860 | 0.759 |
| DREAMS | 18 | 0.297 | 0.500 | 0.560 |
| HMC (PhysioNet) | 151 | 0.645 | 0.735 | 0.672 |
| HomePAP (NSRR) | 233 | 0.630 | 0.728 | 0.667 |

Aggregate values over all nights of each cohort. Results on the Alzheimer, Parkinson and LSEC cohorts are not published.

## Data and attribution

Trained on data used under the terms of its provider; the weights are published under the MIT licence and contain no data from the training set. Users of these weights must cite the training dataset (see {doc}`../DATA`).
