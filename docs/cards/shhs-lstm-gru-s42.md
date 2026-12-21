# zoo/shhs/lstm-gru

`shhs/lstm-gru-s42`: lstm epoch encoder, gru sequence encoder, trained on SHHS visit 1 (seed 42).

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/shhs/lstm-gru")
```

## Model

| field | value |
|---|---|
| epoch encoder | `lstm` |
| sequence encoder | `gru` |
| modalities | EEG, EOG, EMG (100 Hz, 30-s epochs) |
| sequence length | 21 epochs |
| published stages | EEG, EOG, EMG, S2_F, S3_F (default `S3_F`) |
| fusion points / hook | F / `identity` |
| trainable parameters (S3_F) | 2,354,084 |
| cache profile | `clean` |
| physioex | >= 2.2.0 |
| weights | `xmai-lab/physioex-zoo` `shhs/lstm-gru-s42/` at `a589b783fb` |

## Test results (held-out subjects of the training set)

| κ | accuracy | macro-F1 | epochs |
|---|---|---|---|
| 0.822 | 0.874 | 0.806 | 1,407,487 |

Per dataset κ: shhs_visit1 0.822.

## Evaluation-only cohorts (never seen in training)

| cohort | nights | κ | accuracy | macro-F1 |
|---|---|---|---|---|
| CCSHS (NSRR) | 300 | 0.807 | 0.863 | 0.808 |
| DCSM | 255 | 0.811 | 0.871 | 0.765 |
| DREAMS | 18 | 0.328 | 0.519 | 0.562 |
| HMC (PhysioNet) | 151 | 0.683 | 0.763 | 0.695 |
| HomePAP (NSRR) | 233 | 0.621 | 0.718 | 0.660 |

Aggregate values over all nights of each cohort. Results on the Alzheimer, Parkinson and LSEC cohorts are not published.

## Data and attribution

Trained on data used under the terms of its provider; the weights are published under the MIT licence and contain no data from the training set. Users of these weights must cite the training dataset (see {doc}`../DATA`).
