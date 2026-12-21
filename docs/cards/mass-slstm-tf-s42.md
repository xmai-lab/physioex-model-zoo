# zoo/mass/slstm-tf

`mass/slstm-tf-s42`: slstm epoch encoder, tf sequence encoder, trained on MASS SS01-SS05 (seed 42).

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/mass/slstm-tf")
```

## Model

| field | value |
|---|---|
| epoch encoder | `slstm` |
| sequence encoder | `tf` |
| modalities | EEG, EOG, EMG (100 Hz, 30-s epochs) |
| sequence length | 20 epochs |
| published stages | EEG, EOG, EMG, S2_F, S3_F (default `S3_F`) |
| fusion points / hook | F / `identity` |
| trainable parameters (S3_F) | 6,272,276 |
| cache profile | `clean` |
| physioex | >= 2.2.0 |
| weights | `xmai-lab/physioex-zoo` `mass/slstm-tf-s42/` at `a589b783fb` |

## Test results (held-out subjects of the training set)

| κ | accuracy | macro-F1 | epochs |
|---|---|---|---|
| 0.826 | 0.879 | 0.835 | 40,069 |

Per dataset κ: mass_ss01 0.792, mass_ss02 0.837, mass_ss03 0.806, mass_ss04 0.856, mass_ss05 0.833.

## Evaluation-only cohorts (never seen in training)

| cohort | nights | κ | accuracy | macro-F1 |
|---|---|---|---|---|
| CCSHS (NSRR) | 300 | 0.798 | 0.857 | 0.801 |
| DCSM | 255 | 0.694 | 0.789 | 0.701 |
| DREAMS | 18 | 0.568 | 0.769 | 0.701 |
| HMC (PhysioNet) | 151 | 0.579 | 0.685 | 0.640 |
| HomePAP (NSRR) | 233 | 0.720 | 0.798 | 0.749 |

Aggregate values over all nights of each cohort. Results on the Alzheimer, Parkinson and LSEC cohorts are not published.

## Data and attribution

Trained on data used under the terms of its provider; the weights are published under the MIT licence and contain no data from the training set. Users of these weights must cite the training dataset (see {doc}`../DATA`).
