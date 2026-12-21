# zoo/shhs/slstm-gru

`shhs/slstm-gru-s42`: slstm epoch encoder, gru sequence encoder, trained on SHHS visit 1 (seed 42).

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/shhs/slstm-gru")
```

## Model

| field | value |
|---|---|
| epoch encoder | `slstm` |
| sequence encoder | `gru` |
| modalities | EEG, EOG, EMG (100 Hz, 30-s epochs) |
| sequence length | 21 epochs |
| published stages | EEG, EOG, EMG, S2_F, S3_F (default `S3_F`) |
| fusion points / hook | F / `identity` |
| trainable parameters (S3_F) | 3,211,028 |
| cache profile | `clean` |
| physioex | >= 2.2.0 |
| weights | `xmai-lab/physioex-zoo` `shhs/slstm-gru-s42/` at `a589b783fb` |

## Test results (held-out subjects of the training set)

| κ | accuracy | macro-F1 | epochs |
|---|---|---|---|
| 0.827 | 0.877 | 0.812 | 1,407,487 |

Per dataset κ: shhs_visit1 0.827.

## Evaluation-only cohorts (never seen in training)

| cohort | nights | κ | accuracy | macro-F1 |
|---|---|---|---|---|
| CCSHS (NSRR) | 300 | 0.593 | 0.706 | 0.628 |
| DCSM | 255 | 0.606 | 0.748 | 0.614 |
| DREAMS | 18 | 0.355 | 0.552 | 0.582 |
| HMC (PhysioNet) | 151 | 0.554 | 0.666 | 0.592 |
| HomePAP (NSRR) | 233 | 0.588 | 0.701 | 0.631 |

Aggregate values over all nights of each cohort. Results on the Alzheimer, Parkinson and LSEC cohorts are not published.

## Data and attribution

Trained on data used under the terms of its provider; the weights are published under the MIT licence and contain no data from the training set. Users of these weights must cite the training dataset (see {doc}`../DATA`).
