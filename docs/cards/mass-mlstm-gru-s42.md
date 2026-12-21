# zoo/mass/mlstm-gru

`mass/mlstm-gru-s42`: mlstm epoch encoder, gru sequence encoder, trained on MASS SS01-SS05 (seed 42).

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/mass/mlstm-gru")
```

## Model

| field | value |
|---|---|
| epoch encoder | `mlstm` |
| sequence encoder | `gru` |
| modalities | EEG, EOG, EMG (100 Hz, 30-s epochs) |
| sequence length | 20 epochs |
| published stages | EEG, EOG, EMG, S2_F, S3_F (default `S3_F`) |
| fusion points / hook | F / `identity` |
| trainable parameters (S3_F) | 8,638,436 |
| cache profile | `clean` |
| physioex | >= 2.2.0 |
| weights | `xmai-lab/physioex-zoo` `mass/mlstm-gru-s42/` at `a589b783fb` |

## Test results (held-out subjects of the training set)

| κ | accuracy | macro-F1 | epochs |
|---|---|---|---|
| 0.823 | 0.877 | 0.835 | 40,069 |

Per dataset κ: mass_ss01 0.798, mass_ss02 0.826, mass_ss03 0.803, mass_ss04 0.852, mass_ss05 0.829.

## Evaluation-only cohorts (never seen in training)

| cohort | nights | κ | accuracy | macro-F1 |
|---|---|---|---|---|
| CCSHS (NSRR) | 300 | 0.775 | 0.840 | 0.782 |
| DCSM | 255 | 0.663 | 0.766 | 0.682 |
| DREAMS | 18 | 0.570 | 0.771 | 0.699 |
| HMC (PhysioNet) | 151 | 0.543 | 0.657 | 0.609 |
| HomePAP (NSRR) | 233 | 0.709 | 0.789 | 0.737 |

Aggregate values over all nights of each cohort. Results on the Alzheimer, Parkinson and LSEC cohorts are not published.

## Data and attribution

Trained on data used under the terms of its provider; the weights are published under the MIT licence and contain no data from the training set. Users of these weights must cite the training dataset (see {doc}`../DATA`).
