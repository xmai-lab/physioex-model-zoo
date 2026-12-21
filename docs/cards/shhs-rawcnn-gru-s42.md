# zoo/shhs/rawcnn-gru

`shhs/rawcnn-gru-s42`: rawcnn epoch encoder, gru sequence encoder, trained on SHHS visit 1 (seed 42).

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/shhs/rawcnn-gru")
```

## Model

| field | value |
|---|---|
| epoch encoder | `rawcnn` |
| sequence encoder | `gru` |
| modalities | EEG, EOG, EMG (100 Hz, 30-s epochs) |
| sequence length | 21 epochs |
| published stages | EEG, EOG, EMG, S2_F, S3_F (default `S3_F`) |
| fusion points / hook | F / `identity` |
| trainable parameters (S3_F) | 9,529,292 |
| cache profile | `clean` |
| physioex | >= 2.2.0 |
| weights | `xmai-lab/physioex-zoo` `shhs/rawcnn-gru-s42/` at `a589b783fb` |

## Test results (held-out subjects of the training set)

| κ | accuracy | macro-F1 | epochs |
|---|---|---|---|
| 0.818 | 0.871 | 0.804 | 1,407,487 |

Per dataset κ: shhs_visit1 0.818.

## Evaluation-only cohorts (never seen in training)

| cohort | nights | κ | accuracy | macro-F1 |
|---|---|---|---|---|
| CCSHS (NSRR) | 300 | 0.835 | 0.882 | 0.834 |
| DCSM | 255 | 0.778 | 0.846 | 0.757 |
| DREAMS | 18 | 0.448 | 0.653 | 0.647 |
| HMC (PhysioNet) | 151 | 0.732 | 0.798 | 0.734 |
| HomePAP (NSRR) | 233 | 0.657 | 0.746 | 0.690 |

Aggregate values over all nights of each cohort. Results on the Alzheimer, Parkinson and LSEC cohorts are not published.

## Data and attribution

Trained on data used under the terms of its provider; the weights are published under the MIT licence and contain no data from the training set. Users of these weights must cite the training dataset (see {doc}`../DATA`).
