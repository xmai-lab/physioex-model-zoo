# zoo/shhs/rawcnn-tcn

`shhs/rawcnn-tcn-s42`: rawcnn epoch encoder, tcn sequence encoder, trained on SHHS visit 1 (seed 42).

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/shhs/rawcnn-tcn")
```

## Model

| field | value |
|---|---|
| epoch encoder | `rawcnn` |
| sequence encoder | `tcn` |
| modalities | EEG, EOG, EMG (100 Hz, 30-s epochs) |
| sequence length | 21 epochs |
| published stages | EEG, EOG, EMG, S2_F, S3_F (default `S3_F`) |
| fusion points / hook | F / `identity` |
| trainable parameters (S3_F) | 9,424,844 |
| cache profile | `clean` |
| physioex | >= 2.2.0 |
| weights | `xmai-lab/physioex-zoo` `shhs/rawcnn-tcn-s42/` at `a589b783fb` |

## Test results (held-out subjects of the training set)

| κ | accuracy | macro-F1 | epochs |
|---|---|---|---|
| 0.815 | 0.869 | 0.798 | 1,407,487 |

Per dataset κ: shhs_visit1 0.815.

## Evaluation-only cohorts (never seen in training)

| cohort | nights | κ | accuracy | macro-F1 |
|---|---|---|---|---|
| CCSHS (NSRR) | 300 | 0.838 | 0.885 | 0.829 |
| DCSM | 255 | 0.800 | 0.862 | 0.764 |
| DREAMS | 18 | 0.452 | 0.655 | 0.629 |
| HMC (PhysioNet) | 151 | 0.723 | 0.792 | 0.725 |
| HomePAP (NSRR) | 233 | 0.657 | 0.747 | 0.688 |

Aggregate values over all nights of each cohort. Results on the Alzheimer, Parkinson and LSEC cohorts are not published.

## Data and attribution

Trained on data used under the terms of its provider; the weights are published under the MIT licence and contain no data from the training set. Users of these weights must cite the training dataset (see {doc}`../DATA`).
