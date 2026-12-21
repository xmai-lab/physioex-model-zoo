# zoo/mass/mamba-mamba

`mass/mamba-mamba-s42`: mamba epoch encoder, mamba sequence encoder, trained on MASS SS01-SS05 (seed 42).

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/mass/mamba-mamba")
```

## Model

| field | value |
|---|---|
| epoch encoder | `mamba` |
| sequence encoder | `mamba` |
| modalities | EEG, EOG, EMG (100 Hz, 30-s epochs) |
| sequence length | 20 epochs |
| published stages | EEG, EOG, EMG, S2_F, S3_F (default `S3_F`) |
| fusion points / hook | F / `identity` |
| trainable parameters (S3_F) | 6,027,044 |
| cache profile | `clean` |
| physioex | >= 2.2.0 |
| weights | `xmai-lab/physioex-zoo` `mass/mamba-mamba-s42/` at `a589b783fb` |

## Test results (held-out subjects of the training set)

| κ | accuracy | macro-F1 | epochs |
|---|---|---|---|
| 0.825 | 0.879 | 0.835 | 40,069 |

Per dataset κ: mass_ss01 0.798, mass_ss02 0.836, mass_ss03 0.802, mass_ss04 0.857, mass_ss05 0.824.

## Evaluation-only cohorts (never seen in training)

| cohort | nights | κ | accuracy | macro-F1 |
|---|---|---|---|---|
| CCSHS (NSRR) | 300 | 0.788 | 0.850 | 0.793 |
| DCSM | 255 | 0.714 | 0.803 | 0.709 |
| DREAMS | 18 | 0.583 | 0.775 | 0.699 |
| HMC (PhysioNet) | 151 | 0.551 | 0.665 | 0.611 |
| HomePAP (NSRR) | 233 | 0.716 | 0.795 | 0.745 |

Aggregate values over all nights of each cohort. Results on the Alzheimer, Parkinson and LSEC cohorts are not published.

## Data and attribution

Trained on data used under the terms of its provider; the weights are published under the MIT licence and contain no data from the training set. Users of these weights must cite the training dataset (see {doc}`../DATA`).
