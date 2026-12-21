# zoo/mass/lstm-s4d

`mass/lstm-s4d-s42`: lstm epoch encoder, s4d sequence encoder, trained on MASS SS01-SS05 (seed 42).

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/mass/lstm-s4d")
```

## Model

| field | value |
|---|---|
| epoch encoder | `lstm` |
| sequence encoder | `s4d` |
| modalities | EEG, EOG, EMG (100 Hz, 30-s epochs) |
| sequence length | 20 epochs |
| published stages | EEG, EOG, EMG, S2_F, S3_F (default `S3_F`) |
| fusion points / hook | F / `identity` |
| trainable parameters (S3_F) | 2,254,244 |
| cache profile | `clean` |
| physioex | >= 2.2.0 |
| weights | `xmai-lab/physioex-zoo` `mass/lstm-s4d-s42/` at `a589b783fb` |

## Test results (held-out subjects of the training set)

| κ | accuracy | macro-F1 | epochs |
|---|---|---|---|
| 0.820 | 0.875 | 0.830 | 40,069 |

Per dataset κ: mass_ss01 0.791, mass_ss02 0.826, mass_ss03 0.800, mass_ss04 0.848, mass_ss05 0.825.

## Evaluation-only cohorts (never seen in training)

| cohort | nights | κ | accuracy | macro-F1 |
|---|---|---|---|---|
| CCSHS (NSRR) | 300 | 0.783 | 0.846 | 0.785 |
| DCSM | 255 | 0.663 | 0.767 | 0.684 |
| DREAMS | 18 | 0.578 | 0.768 | 0.658 |
| HMC (PhysioNet) | 151 | 0.554 | 0.667 | 0.613 |
| HomePAP (NSRR) | 233 | 0.709 | 0.790 | 0.739 |

Aggregate values over all nights of each cohort. Results on the Alzheimer, Parkinson and LSEC cohorts are not published.

## Data and attribution

Trained on data used under the terms of its provider; the weights are published under the MIT licence and contain no data from the training set. Users of these weights must cite the training dataset (see {doc}`../DATA`).
