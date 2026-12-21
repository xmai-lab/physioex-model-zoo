# zoo/shhs/patch-gru

`shhs/patch-gru-s42`: patch epoch encoder, gru sequence encoder, trained on SHHS visit 1 (seed 42).

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/shhs/patch-gru")
```

## Model

| field | value |
|---|---|
| epoch encoder | `patch` |
| sequence encoder | `gru` |
| modalities | EEG, EOG, EMG (100 Hz, 30-s epochs) |
| sequence length | 21 epochs |
| published stages | EEG, EOG, EMG, S2_F, S3_F (default `S3_F`) |
| fusion points / hook | F / `identity` |
| trainable parameters (S3_F) | 5,345,900 |
| cache profile | `clean` |
| physioex | >= 2.2.0 |
| weights | `xmai-lab/physioex-zoo` `shhs/patch-gru-s42/` at `a589b783fb` |

## Test results (held-out subjects of the training set)

| κ | accuracy | macro-F1 | epochs |
|---|---|---|---|
| 0.813 | 0.868 | 0.800 | 1,407,487 |

Per dataset κ: shhs_visit1 0.813.

## Evaluation-only cohorts (never seen in training)

| cohort | nights | κ | accuracy | macro-F1 |
|---|---|---|---|---|
| CCSHS (NSRR) | 300 | 0.833 | 0.881 | 0.830 |
| DCSM | 255 | 0.742 | 0.819 | 0.743 |
| DREAMS | 18 | 0.434 | 0.644 | 0.611 |
| HMC (PhysioNet) | 151 | 0.727 | 0.796 | 0.735 |
| HomePAP (NSRR) | 233 | 0.654 | 0.745 | 0.688 |

Aggregate values over all nights of each cohort. Results on the Alzheimer, Parkinson and LSEC cohorts are not published.

## Data and attribution

Trained on data used under the terms of its provider; the weights are published under the MIT licence and contain no data from the training set. Users of these weights must cite the training dataset (see {doc}`../DATA`).
