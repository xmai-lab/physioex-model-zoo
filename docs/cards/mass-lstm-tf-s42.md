# zoo/mass/lstm-tf

`mass/lstm-tf-s42`: lstm epoch encoder, tf sequence encoder, trained on MASS SS01-SS05 (seed 42).

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/mass/lstm-tf")
```

## Model

| field | value |
|---|---|
| epoch encoder | `lstm` |
| sequence encoder | `tf` |
| modalities | EEG, EOG, EMG (100 Hz, 30-s epochs) |
| sequence length | 20 epochs |
| published stages | EEG, EOG, EMG, S2_F, S3_F (default `S3_F`) |
| fusion points / hook | F / `identity` |
| trainable parameters (S3_F) | 5,415,332 |
| cache profile | `clean` |
| physioex | >= 2.2.0 |
| weights | `xmai-lab/physioex-zoo` `mass/lstm-tf-s42/` at `a589b783fb` |

## Test results (held-out subjects of the training set)

| κ | accuracy | macro-F1 | epochs |
|---|---|---|---|
| 0.823 | 0.877 | 0.833 | 40,069 |

Per dataset κ: mass_ss01 0.793, mass_ss02 0.832, mass_ss03 0.802, mass_ss04 0.854, mass_ss05 0.826.

## Evaluation-only cohorts (never seen in training)

| cohort | nights | κ | accuracy | macro-F1 |
|---|---|---|---|---|
| CCSHS (NSRR) | 300 | 0.792 | 0.852 | 0.796 |
| DCSM | 255 | 0.681 | 0.779 | 0.697 |
| DREAMS | 18 | 0.562 | 0.765 | 0.652 |
| HMC (PhysioNet) | 151 | 0.575 | 0.683 | 0.632 |
| HomePAP (NSRR) | 233 | 0.713 | 0.793 | 0.742 |

Aggregate values over all nights of each cohort. Results on the Alzheimer, Parkinson and LSEC cohorts are not published.

## Data and attribution

Trained on data used under the terms of its provider; the weights are published under the MIT licence and contain no data from the training set. Users of these weights must cite the training dataset (see {doc}`../DATA`).
