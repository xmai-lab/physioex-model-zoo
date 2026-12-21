# zoo/mass/lstm-tcn

`mass/lstm-tcn-s42`: lstm epoch encoder, tcn sequence encoder, trained on MASS SS01-SS05 (seed 42).

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/mass/lstm-tcn")
```

## Model

| field | value |
|---|---|
| epoch encoder | `lstm` |
| sequence encoder | `tcn` |
| modalities | EEG, EOG, EMG (100 Hz, 30-s epochs) |
| sequence length | 20 epochs |
| published stages | EEG, EOG, EMG, S2_F, S3_F (default `S3_F`) |
| fusion points / hook | F / `identity` |
| trainable parameters (S3_F) | 2,249,636 |
| cache profile | `clean` |
| physioex | >= 2.2.0 |
| weights | `xmai-lab/physioex-zoo` `mass/lstm-tcn-s42/` at `a589b783fb` |

## Test results (held-out subjects of the training set)

| κ | accuracy | macro-F1 | epochs |
|---|---|---|---|
| 0.814 | 0.872 | 0.825 | 40,069 |

Per dataset κ: mass_ss01 0.780, mass_ss02 0.824, mass_ss03 0.793, mass_ss04 0.844, mass_ss05 0.824.

## Evaluation-only cohorts (never seen in training)

| cohort | nights | κ | accuracy | macro-F1 |
|---|---|---|---|---|
| CCSHS (NSRR) | 300 | 0.766 | 0.835 | 0.775 |
| DCSM | 255 | 0.675 | 0.777 | 0.675 |
| DREAMS | 18 | 0.511 | 0.741 | 0.601 |
| HMC (PhysioNet) | 151 | 0.544 | 0.661 | 0.600 |
| HomePAP (NSRR) | 233 | 0.698 | 0.784 | 0.721 |

Aggregate values over all nights of each cohort. Results on the Alzheimer, Parkinson and LSEC cohorts are not published.

## Data and attribution

Trained on data used under the terms of its provider; the weights are published under the MIT licence and contain no data from the training set. Users of these weights must cite the training dataset (see {doc}`../DATA`).
