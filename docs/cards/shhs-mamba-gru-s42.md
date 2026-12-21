# zoo/shhs/mamba-gru

`shhs/mamba-gru-s42`: mamba epoch encoder, gru sequence encoder, trained on SHHS visit 1 (seed 42).

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/shhs/mamba-gru")
```

## Model

| field | value |
|---|---|
| epoch encoder | `mamba` |
| sequence encoder | `gru` |
| modalities | EEG, EOG, EMG (100 Hz, 30-s epochs) |
| sequence length | 21 epochs |
| published stages | EEG, EOG, EMG, S2_F, S3_F (default `S3_F`) |
| fusion points / hook | F / `identity` |
| trainable parameters (S3_F) | 4,125,476 |
| cache profile | `clean` |
| physioex | >= 2.2.0 |
| weights | `xmai-lab/physioex-zoo` `shhs/mamba-gru-s42/` at `a589b783fb` |

## Test results (held-out subjects of the training set)

| κ | accuracy | macro-F1 | epochs |
|---|---|---|---|
| 0.826 | 0.876 | 0.814 | 1,407,487 |

Per dataset κ: shhs_visit1 0.826.

## Evaluation-only cohorts (never seen in training)

| cohort | nights | κ | accuracy | macro-F1 |
|---|---|---|---|---|
| CCSHS (NSRR) | 300 | 0.751 | 0.820 | 0.764 |
| DCSM | 255 | 0.780 | 0.852 | 0.751 |
| DREAMS | 18 | 0.393 | 0.589 | 0.591 |
| HMC (PhysioNet) | 151 | 0.647 | 0.732 | 0.675 |
| HomePAP (NSRR) | 233 | 0.641 | 0.733 | 0.681 |

Aggregate values over all nights of each cohort. Results on the Alzheimer, Parkinson and LSEC cohorts are not published.

## Data and attribution

Trained on data used under the terms of its provider; the weights are published under the MIT licence and contain no data from the training set. Users of these weights must cite the training dataset (see {doc}`../DATA`).
