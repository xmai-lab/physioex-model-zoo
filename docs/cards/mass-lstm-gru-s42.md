# zoo/mass/lstm-gru

`mass/lstm-gru-s42`: lstm epoch encoder, gru sequence encoder, trained on MASS SS01-SS05 (seed 42).

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/mass/lstm-gru")
```

## Model

| field | value |
|---|---|
| epoch encoder | `lstm` |
| sequence encoder | `gru` |
| modalities | EEG, EOG, EMG (100 Hz, 30-s epochs) |
| sequence length | 20 epochs |
| published stages | EEG, EOG, EMG, S2_F, S3_F (default `S3_F`) |
| fusion points / hook | F / `identity` |
| trainable parameters (S3_F) | 2,354,084 |
| cache profile | `clean` |
| physioex | >= 2.2.0 |
| weights | `xmai-lab/physioex-zoo` `mass/lstm-gru-s42/` at `a589b783fb` |

## Test results (held-out subjects of the training set)

| κ | accuracy | macro-F1 | epochs |
|---|---|---|---|
| 0.820 | 0.875 | 0.831 | 40,069 |

Per dataset κ: mass_ss01 0.795, mass_ss02 0.831, mass_ss03 0.794, mass_ss04 0.848, mass_ss05 0.829.

## Evaluation-only cohorts (never seen in training)

| cohort | nights | κ | accuracy | macro-F1 |
|---|---|---|---|---|
| CCSHS (NSRR) | 300 | 0.777 | 0.842 | 0.779 |
| DCSM | 255 | 0.695 | 0.791 | 0.696 |
| DREAMS | 18 | 0.566 | 0.763 | 0.657 |
| HMC (PhysioNet) | 151 | 0.555 | 0.669 | 0.617 |
| HomePAP (NSRR) | 233 | 0.712 | 0.791 | 0.746 |

Aggregate values over all nights of each cohort. Results on the Alzheimer, Parkinson and LSEC cohorts are not published.

## Data and attribution

Trained on data used under the terms of its provider; the weights are published under the MIT licence and contain no data from the training set. Users of these weights must cite the training dataset (see {doc}`../DATA`).
