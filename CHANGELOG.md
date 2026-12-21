# Changelog

## 1.0.0 (2026-12-21)

First release.

- 44 published members (`zoo/<trainset>/<epoch>-<seq>`, MASS and SHHS), registered through the
  `physioex.models` and `physioex.lrp_adapters` entry points.
- `load_from_pretrained("zoo/...")` / `physioex_zoo.pretrained.from_pretrained`: weights from the
  Hugging Face repo `xmai-lab/physioex-zoo` at a pinned revision, per-member `config.json`,
  cache recipe check.
- `physioex_zoo.data`: input pipeline on the physioex cache v2, input parity with the v1 loader.
- Splits are no longer shipped: `load_split` downloads them from the HF repo (`splits/`) at a
  pinned revision, or reads a local file.
- Foundation encoders `zoo/fm/<name>` (`physioex-zoo[foundation]`): 9 EEG foundation models
  loaded from their authors' pinned sources (not re-hosted), with the licence of origin.
- κ parity on cache v2: all 44 members reproduce their published test κ (|Δκ| ≤ 0.002 gate,
  max |Δκ| 0.00000), `physioex_zoo.evaluate.voting_eval`.
- Depends on `physioex>=2.2,<3` (PyPI).
- Training recipes on physioex's step engine (C5): `physioex_zoo.recipes` (S1, S2, S3,
  whole-night) and `physioex-zoo train` / `physioex-zoo eval`.
- Documentation site with generated model cards, the grid, data licences and the API reference.
- Licence review of the training data (`reports/licence_review.md`).
