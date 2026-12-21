# zoo/mass/s4d-tf

`mass/s4d-tf-s42`: s4d epoch encoder, tf sequence encoder, trained on MASS SS01-SS05 (seed 42).

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/mass/s4d-tf")
```

## Model

| field | value |
|---|---|
| epoch encoder | `s4d` |
| sequence encoder | `tf` |
| modalities | EEG, EOG, EMG (100 Hz, 30-s epochs) |
| sequence length | 20 epochs |
| published stages | EEG, EOG, EMG, S2_F, S3_F (default `S3_F`) |
| fusion points / hook | F / `identity` |
| trainable parameters (S3_F) | 5,185,316 |
| cache profile | `clean` |
| physioex | >= 2.2.0 |
| weights | `xmai-lab/physioex-zoo` `mass/s4d-tf-s42/` at `a589b783fb` |

## Test results (held-out subjects of the training set)

| κ | accuracy | macro-F1 | epochs |
|---|---|---|---|
| 0.816 | 0.873 | 0.825 | 40,069 |

Per dataset κ: mass_ss01 0.784, mass_ss02 0.809, mass_ss03 0.801, mass_ss04 0.850, mass_ss05 0.822.

## Evaluation-only cohorts (never seen in training)

| cohort | nights | κ | accuracy | macro-F1 |
|---|---|---|---|---|
| CCSHS (NSRR) | 300 | 0.796 | 0.856 | 0.801 |
| DCSM | 255 | 0.717 | 0.805 | 0.703 |
| DREAMS | 18 | 0.558 | 0.757 | 0.674 |
| HMC (PhysioNet) | 151 | 0.588 | 0.692 | 0.651 |
| HomePAP (NSRR) | 233 | 0.712 | 0.792 | 0.739 |

Aggregate values over all nights of each cohort. Results on the Alzheimer, Parkinson and LSEC cohorts are not published.

## Data and attribution

Trained on data used under the terms of its provider; the weights are published under the MIT licence and contain no data from the training set. Users of these weights must cite the training dataset (see {doc}`../DATA`).
