# zoo/mass/rawcnn-gru

`mass/rawcnn-gru-s42`: rawcnn epoch encoder, gru sequence encoder, trained on MASS SS01-SS05 (seed 42).

```python
from physioex.models import load_from_pretrained

model = load_from_pretrained("zoo/mass/rawcnn-gru")
```

## Model

| field | value |
|---|---|
| epoch encoder | `rawcnn` |
| sequence encoder | `gru` |
| modalities | EEG, EOG, EMG (100 Hz, 30-s epochs) |
| sequence length | 20 epochs |
| published stages | EEG, EOG, EMG, S2_F, S3_F (default `S3_F`) |
| fusion points / hook | F / `identity` |
| trainable parameters (S3_F) | 9,529,292 |
| cache profile | `clean` |
| physioex | >= 2.2.0 |
| weights | `xmai-lab/physioex-zoo` `mass/rawcnn-gru-s42/` at `a589b783fb` |

## Test results (held-out subjects of the training set)

| κ | accuracy | macro-F1 | epochs |
|---|---|---|---|
| 0.810 | 0.869 | 0.815 | 40,069 |

Per dataset κ: mass_ss01 0.772, mass_ss02 0.816, mass_ss03 0.792, mass_ss04 0.835, mass_ss05 0.828.

## Evaluation-only cohorts (never seen in training)

| cohort | nights | κ | accuracy | macro-F1 |
|---|---|---|---|---|
| CCSHS (NSRR) | 300 | 0.683 | 0.771 | 0.706 |
| DCSM | 255 | 0.625 | 0.740 | 0.623 |
| DREAMS | 18 | 0.589 | 0.780 | 0.686 |
| HMC (PhysioNet) | 151 | 0.522 | 0.645 | 0.584 |
| HomePAP (NSRR) | 233 | 0.663 | 0.758 | 0.690 |

Aggregate values over all nights of each cohort. Results on the Alzheimer, Parkinson and LSEC cohorts are not published.

## Data and attribution

Trained on data used under the terms of its provider; the weights are published under the MIT licence and contain no data from the training set. Users of these weights must cite the training dataset (see {doc}`../DATA`).
