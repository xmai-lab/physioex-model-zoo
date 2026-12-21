# zoo/mass/patch-gru

`mass/patch-gru-s42`: patch epoch encoder, gru sequence encoder, trained on MASS SS01-SS05 (seed 42).

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/mass/patch-gru")
```

## Model

| field | value |
|---|---|
| epoch encoder | `patch` |
| sequence encoder | `gru` |
| modalities | EEG, EOG, EMG (100 Hz, 30-s epochs) |
| sequence length | 20 epochs |
| published stages | EEG, EOG, EMG, S2_F, S3_F (default `S3_F`) |
| fusion points / hook | F / `identity` |
| trainable parameters (S3_F) | 5,345,900 |
| cache profile | `clean` |
| physioex | >= 2.2.0 |
| weights | `xmai-lab/physioex-zoo` `mass/patch-gru-s42/` at `a589b783fb` |

## Test results (held-out subjects of the training set)

| κ | accuracy | macro-F1 | epochs |
|---|---|---|---|
| 0.807 | 0.866 | 0.813 | 40,069 |

Per dataset κ: mass_ss01 0.773, mass_ss02 0.811, mass_ss03 0.776, mass_ss04 0.841, mass_ss05 0.828.

## Evaluation-only cohorts (never seen in training)

| cohort | nights | κ | accuracy | macro-F1 |
|---|---|---|---|---|
| CCSHS (NSRR) | 300 | 0.710 | 0.791 | 0.721 |
| DCSM | 255 | 0.594 | 0.716 | 0.627 |
| DREAMS | 18 | 0.596 | 0.782 | 0.706 |
| HMC (PhysioNet) | 151 | 0.500 | 0.625 | 0.572 |
| HomePAP (NSRR) | 233 | 0.664 | 0.756 | 0.709 |

Aggregate values over all nights of each cohort. Results on the Alzheimer, Parkinson and LSEC cohorts are not published.

## Data and attribution

Trained on data used under the terms of its provider; the weights are published under the MIT licence and contain no data from the training set. Users of these weights must cite the training dataset (see {doc}`../DATA`).
