# Data sheet

## 1. The zoo stores no data

This repository and the published package contain code, configuration and model metadata only. No
recordings, hypnograms, subject identifiers or derived per-subject files are stored here, in issues or in
pull requests. Pretrained weights are hosted on the Hugging Face Hub and carry aggregate evaluation
numbers only.

## 2. Training data of the zoo members

| dataset | access | agreement |
|---|---|---|
| MASS (Montreal Archive of Sleep Studies) | on request | MASS consortium agreement |
| SHHS (Sleep Heart Health Study) | NSRR | NSRR data-use agreement (DUA) |

Users who want to retrain or evaluate a member must obtain these datasets themselves under the same
agreements.

## 3. Preprocessing and cache layout

Raw recordings are converted to the physioex cache (layout v2). The layout, the channel selection and the
preprocessing are defined and documented in physioex, not here: see the
[physioex documentation](https://guidogagl.github.io/physioex/).

## 4. Changelog

| date | change |
|---|---|
| 2026-12-20 | first version (scaffold) |
