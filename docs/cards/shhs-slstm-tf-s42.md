# zoo/shhs/slstm-tf

`shhs/slstm-tf-s42`: slstm epoch encoder, tf sequence encoder, trained on SHHS visit 1 (seed 42).

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/shhs/slstm-tf")
```

## Model

| field | value |
|---|---|
| epoch encoder | `slstm` |
| sequence encoder | `tf` |
| modalities | EEG, EOG, EMG (100 Hz, 30-s epochs) |
| sequence length | 21 epochs |
| published stages | EEG, EOG, EMG, S2_F, S3_F (default `S3_F`) |
| fusion points / hook | F / `identity` |
| trainable parameters (S3_F) | 6,272,276 |
| cache profile | `clean` |
| physioex | >= 2.2.0 |
| weights | `xmai-lab/physioex-zoo` `shhs/slstm-tf-s42/` at `a589b783fb` |

## Test results (held-out subjects of the training set)

| κ | accuracy | macro-F1 | epochs |
|---|---|---|---|
| 0.827 | 0.877 | 0.813 | 1,407,487 |

Per dataset κ: shhs_visit1 0.827.

## Evaluation-only cohorts (never seen in training)

| cohort | nights | κ | accuracy | macro-F1 |
|---|---|---|---|---|
| CCSHS (NSRR) | 300 | 0.784 | 0.846 | 0.798 |
| DCSM | 255 | 0.784 | 0.853 | 0.751 |
| DREAMS | 18 | 0.414 | 0.616 | 0.609 |
| HMC (PhysioNet) | 151 | 0.700 | 0.774 | 0.712 |
| HomePAP (NSRR) | 233 | 0.616 | 0.715 | 0.658 |

Aggregate values over all nights of each cohort. Results on the Alzheimer, Parkinson and LSEC cohorts are not published.

## Data and attribution

Trained on data used under the terms of its provider; the weights are published under the MIT licence and contain no data from the training set. Users of these weights must cite the training dataset (see {doc}`../DATA`).
