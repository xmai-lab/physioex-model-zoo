# zoo/shhs/lstm-mamba

`shhs/lstm-mamba-s42`: lstm epoch encoder, mamba sequence encoder, trained on SHHS visit 1 (seed 42).

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/shhs/lstm-mamba")
```

## Model

| field | value |
|---|---|
| epoch encoder | `lstm` |
| sequence encoder | `mamba` |
| modalities | EEG, EOG, EMG (100 Hz, 30-s epochs) |
| sequence length | 21 epochs |
| published stages | EEG, EOG, EMG, S2_F, S3_F (default `S3_F`) |
| fusion points / hook | F / `identity` |
| trainable parameters (S3_F) | 4,255,652 |
| cache profile | `clean` |
| physioex | >= 2.2.0 |
| weights | `xmai-lab/physioex-zoo` `shhs/lstm-mamba-s42/` at `a589b783fb` |

## Test results (held-out subjects of the training set)

| κ | accuracy | macro-F1 | epochs |
|---|---|---|---|
| 0.822 | 0.874 | 0.804 | 1,407,487 |

Per dataset κ: shhs_visit1 0.822.

## Evaluation-only cohorts (never seen in training)

| cohort | nights | κ | accuracy | macro-F1 |
|---|---|---|---|---|
| CCSHS (NSRR) | 300 | 0.807 | 0.863 | 0.811 |
| DCSM | 255 | 0.791 | 0.858 | 0.757 |
| DREAMS | 18 | 0.365 | 0.570 | 0.591 |
| HMC (PhysioNet) | 151 | 0.697 | 0.772 | 0.709 |
| HomePAP (NSRR) | 233 | 0.629 | 0.725 | 0.666 |

Aggregate values over all nights of each cohort. Results on the Alzheimer, Parkinson and LSEC cohorts are not published.

## Data and attribution

Trained on data used under the terms of its provider; the weights are published under the MIT licence and contain no data from the training set. Users of these weights must cite the training dataset (see {doc}`../DATA`).
