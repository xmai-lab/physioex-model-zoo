# zoo/mass/s4d-s4d

`mass/s4d-s4d-s42`: s4d epoch encoder, s4d sequence encoder, trained on MASS SS01-SS05 (seed 42).

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/mass/s4d-s4d")
```

## Model

| field | value |
|---|---|
| epoch encoder | `s4d` |
| sequence encoder | `s4d` |
| modalities | EEG, EOG, EMG (100 Hz, 30-s epochs) |
| sequence length | 20 epochs |
| published stages | EEG, EOG, EMG, S2_F, S3_F (default `S3_F`) |
| fusion points / hook | F / `identity` |
| trainable parameters (S3_F) | 2,024,228 |
| cache profile | `clean` |
| physioex | >= 2.2.0 |
| weights | `xmai-lab/physioex-zoo` `mass/s4d-s4d-s42/` at `a589b783fb` |

## Test results (held-out subjects of the training set)

| κ | accuracy | macro-F1 | epochs |
|---|---|---|---|
| 0.823 | 0.878 | 0.834 | 40,069 |

Per dataset κ: mass_ss01 0.796, mass_ss02 0.839, mass_ss03 0.802, mass_ss04 0.848, mass_ss05 0.829.

## Evaluation-only cohorts (never seen in training)

| cohort | nights | κ | accuracy | macro-F1 |
|---|---|---|---|---|
| CCSHS (NSRR) | 300 | 0.779 | 0.844 | 0.786 |
| DCSM | 255 | 0.694 | 0.789 | 0.696 |
| DREAMS | 18 | 0.541 | 0.747 | 0.651 |
| HMC (PhysioNet) | 151 | 0.543 | 0.658 | 0.609 |
| HomePAP (NSRR) | 233 | 0.713 | 0.792 | 0.742 |

Aggregate values over all nights of each cohort. Results on the Alzheimer, Parkinson and LSEC cohorts are not published.

## Data and attribution

Trained on data used under the terms of its provider; the weights are published under the MIT licence and contain no data from the training set. Users of these weights must cite the training dataset (see {doc}`../DATA`).
