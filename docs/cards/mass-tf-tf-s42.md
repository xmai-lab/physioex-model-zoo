# zoo/mass/tf-tf

`mass/tf-tf-s42`: tf epoch encoder, tf sequence encoder, trained on MASS SS01-SS05 (seed 42).

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/mass/tf-tf")
```

## Model

| field | value |
|---|---|
| epoch encoder | `tf` |
| sequence encoder | `tf` |
| modalities | EEG, EOG, EMG (100 Hz, 30-s epochs) |
| sequence length | 20 epochs |
| published stages | EEG, EOG, EMG, S2_F, S3_F (default `S3_F`) |
| fusion points / hook | F / `identity` |
| trainable parameters (S3_F) | 8,329,964 |
| cache profile | `clean` |
| physioex | >= 2.2.0 |
| weights | `xmai-lab/physioex-zoo` `mass/tf-tf-s42/` at `a589b783fb` |

## Test results (held-out subjects of the training set)

| κ | accuracy | macro-F1 | epochs |
|---|---|---|---|
| 0.818 | 0.874 | 0.828 | 40,069 |

Per dataset κ: mass_ss01 0.785, mass_ss02 0.831, mass_ss03 0.793, mass_ss04 0.857, mass_ss05 0.820.

## Evaluation-only cohorts (never seen in training)

| cohort | nights | κ | accuracy | macro-F1 |
|---|---|---|---|---|
| CCSHS (NSRR) | 300 | 0.793 | 0.854 | 0.797 |
| DCSM | 255 | 0.681 | 0.780 | 0.691 |
| DREAMS | 18 | 0.591 | 0.784 | 0.694 |
| HMC (PhysioNet) | 151 | 0.557 | 0.671 | 0.616 |
| HomePAP (NSRR) | 233 | 0.707 | 0.789 | 0.734 |

Aggregate values over all nights of each cohort. Results on the Alzheimer, Parkinson and LSEC cohorts are not published.

## Data and attribution

Trained on data used under the terms of its provider; the weights are published under the MIT licence and contain no data from the training set. Users of these weights must cite the training dataset (see {doc}`../DATA`).
