# zoo/mass/slstm-gru

`mass/slstm-gru-s42`: slstm epoch encoder, gru sequence encoder, trained on MASS SS01-SS05 (seed 42).

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/mass/slstm-gru")
```

## Model

| field | value |
|---|---|
| epoch encoder | `slstm` |
| sequence encoder | `gru` |
| modalities | EEG, EOG, EMG (100 Hz, 30-s epochs) |
| sequence length | 20 epochs |
| published stages | EEG, EOG, EMG, S2_F, S3_F (default `S3_F`) |
| fusion points / hook | F / `identity` |
| trainable parameters (S3_F) | 3,211,028 |
| cache profile | `clean` |
| physioex | >= 2.2.0 |
| weights | `xmai-lab/physioex-zoo` `mass/slstm-gru-s42/` at `a589b783fb` |

## Test results (held-out subjects of the training set)

| κ | accuracy | macro-F1 | epochs |
|---|---|---|---|
| 0.821 | 0.876 | 0.832 | 40,069 |

Per dataset κ: mass_ss01 0.790, mass_ss02 0.822, mass_ss03 0.806, mass_ss04 0.850, mass_ss05 0.825.

## Evaluation-only cohorts (never seen in training)

| cohort | nights | κ | accuracy | macro-F1 |
|---|---|---|---|---|
| CCSHS (NSRR) | 300 | 0.785 | 0.848 | 0.788 |
| DCSM | 255 | 0.676 | 0.775 | 0.693 |
| DREAMS | 18 | 0.575 | 0.777 | 0.698 |
| HMC (PhysioNet) | 151 | 0.566 | 0.675 | 0.631 |
| HomePAP (NSRR) | 233 | 0.716 | 0.795 | 0.748 |

Aggregate values over all nights of each cohort. Results on the Alzheimer, Parkinson and LSEC cohorts are not published.

## Data and attribution

Trained on data used under the terms of its provider; the weights are published under the MIT licence and contain no data from the training set. Users of these weights must cite the training dataset (see {doc}`../DATA`).
