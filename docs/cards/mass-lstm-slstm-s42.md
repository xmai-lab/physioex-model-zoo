# zoo/mass/lstm-slstm

`mass/lstm-slstm-s42`: lstm epoch encoder, slstm sequence encoder, trained on MASS SS01-SS05 (seed 42).

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/mass/lstm-slstm")
```

## Model

| field | value |
|---|---|
| epoch encoder | `lstm` |
| sequence encoder | `slstm` |
| modalities | EEG, EOG, EMG (100 Hz, 30-s epochs) |
| sequence length | 20 epochs |
| published stages | EEG, EOG, EMG, S2_F, S3_F (default `S3_F`) |
| fusion points / hook | F / `identity` |
| trainable parameters (S3_F) | 3,341,204 |
| cache profile | `clean` |
| physioex | >= 2.2.0 |
| weights | `xmai-lab/physioex-zoo` `mass/lstm-slstm-s42/` at `a589b783fb` |

## Test results (held-out subjects of the training set)

| κ | accuracy | macro-F1 | epochs |
|---|---|---|---|
| 0.816 | 0.873 | 0.828 | 40,069 |

Per dataset κ: mass_ss01 0.787, mass_ss02 0.833, mass_ss03 0.794, mass_ss04 0.841, mass_ss05 0.824.

## Evaluation-only cohorts (never seen in training)

| cohort | nights | κ | accuracy | macro-F1 |
|---|---|---|---|---|
| CCSHS (NSRR) | 300 | 0.776 | 0.841 | 0.784 |
| DCSM | 255 | 0.671 | 0.773 | 0.687 |
| DREAMS | 18 | 0.590 | 0.770 | 0.667 |
| HMC (PhysioNet) | 151 | 0.553 | 0.668 | 0.614 |
| HomePAP (NSRR) | 233 | 0.703 | 0.786 | 0.734 |

Aggregate values over all nights of each cohort. Results on the Alzheimer, Parkinson and LSEC cohorts are not published.

## Data and attribution

Trained on data used under the terms of its provider; the weights are published under the MIT licence and contain no data from the training set. Users of these weights must cite the training dataset (see {doc}`../DATA`).
