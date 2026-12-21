# zoo/shhs/lstm-slstm

`shhs/lstm-slstm-s42`: lstm epoch encoder, slstm sequence encoder, trained on SHHS visit 1 (seed 42).

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/shhs/lstm-slstm")
```

## Model

| field | value |
|---|---|
| epoch encoder | `lstm` |
| sequence encoder | `slstm` |
| modalities | EEG, EOG, EMG (100 Hz, 30-s epochs) |
| sequence length | 21 epochs |
| published stages | EEG, EOG, EMG, S2_F, S3_F (default `S3_F`) |
| fusion points / hook | F / `identity` |
| trainable parameters (S3_F) | 3,341,204 |
| cache profile | `clean` |
| physioex | >= 2.2.0 |
| weights | `xmai-lab/physioex-zoo` `shhs/lstm-slstm-s42/` at `a589b783fb` |

## Test results (held-out subjects of the training set)

| κ | accuracy | macro-F1 | epochs |
|---|---|---|---|
| 0.824 | 0.875 | 0.809 | 1,407,487 |

Per dataset κ: shhs_visit1 0.824.

## Evaluation-only cohorts (never seen in training)

| cohort | nights | κ | accuracy | macro-F1 |
|---|---|---|---|---|
| CCSHS (NSRR) | 300 | 0.820 | 0.872 | 0.826 |
| DCSM | 255 | 0.809 | 0.868 | 0.773 |
| DREAMS | 18 | 0.335 | 0.538 | 0.598 |
| HMC (PhysioNet) | 151 | 0.712 | 0.783 | 0.720 |
| HomePAP (NSRR) | 233 | 0.617 | 0.714 | 0.662 |

Aggregate values over all nights of each cohort. Results on the Alzheimer, Parkinson and LSEC cohorts are not published.

## Data and attribution

Trained on data used under the terms of its provider; the weights are published under the MIT licence and contain no data from the training set. Users of these weights must cite the training dataset (see {doc}`../DATA`).
