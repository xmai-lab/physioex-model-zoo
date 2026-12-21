# Parity: published test kappa on cache v2 (Z5, #12)

Every published member (S3_F) evaluated with `physioex_zoo.evaluate.voting_eval` on the cache v2
clean profiles, against `final.test` of its published `S3_F/run.json` (HF revision pinned in
`physioex_zoo.pretrained.PINNED`). Test sets: MASS fold 0 (`splits/mass_fold0.json`) and SHHS-1
(`splits/shhs1.json`). Gate: |Δκ| ≤ 0.002 for every member.

Result: 44/44 members pass; max |Δκ| = 0.00000 (shhs/lstm-tcn-s42).

| member | nights | published κ | v2 κ | Δκ | Δacc | Δmacro-F1 | Δepochs |
|---|---:|---:|---:|---:|---:|---:|---:|
| mass/lstm-gru-s42 | 34 | 0.8204 | 0.8204 | +0.00000 | +0.00000 | +0.00000 | 0 |
| mass/lstm-mamba-s42 | 34 | 0.8212 | 0.8212 | +0.00000 | +0.00000 | +0.00000 | 0 |
| mass/lstm-mlstm-s42 | 34 | 0.8128 | 0.8128 | +0.00000 | +0.00000 | +0.00000 | 0 |
| mass/lstm-s4d-s42 | 34 | 0.8195 | 0.8195 | +0.00000 | +0.00000 | +0.00000 | 0 |
| mass/lstm-slstm-s42 | 34 | 0.8162 | 0.8162 | +0.00000 | +0.00000 | +0.00000 | 0 |
| mass/lstm-tcn-s42 | 34 | 0.8143 | 0.8143 | +0.00000 | +0.00000 | +0.00000 | 0 |
| mass/lstm-tf-s42 | 34 | 0.8225 | 0.8225 | +0.00000 | +0.00000 | +0.00000 | 0 |
| mass/mamba-gru-s42 | 34 | 0.8222 | 0.8222 | +0.00000 | +0.00000 | +0.00000 | 0 |
| mass/mamba-mamba-s42 | 34 | 0.8246 | 0.8246 | +0.00000 | +0.00000 | +0.00000 | 0 |
| mass/mlstm-gru-s42 | 34 | 0.8233 | 0.8233 | +0.00000 | +0.00000 | +0.00000 | 0 |
| mass/mlstm-mlstm-s42 | 34 | 0.8228 | 0.8228 | +0.00000 | +0.00000 | +0.00000 | 0 |
| mass/patch-gru-s42 | 34 | 0.8068 | 0.8068 | +0.00000 | +0.00000 | +0.00000 | 0 |
| mass/patchbp-gru-s42 | 34 | 0.8030 | 0.8030 | +0.00000 | +0.00000 | +0.00000 | 0 |
| mass/rawcnn-gru-s42 | 34 | 0.8097 | 0.8097 | +0.00000 | +0.00000 | +0.00000 | 0 |
| mass/rawcnn-tcn-s42 | 34 | 0.8106 | 0.8106 | +0.00000 | +0.00000 | +0.00000 | 0 |
| mass/rawcnnbp-gru-s42 | 34 | 0.8057 | 0.8057 | +0.00000 | +0.00000 | +0.00000 | 0 |
| mass/s4d-gru-s42 | 34 | 0.8193 | 0.8193 | +0.00000 | +0.00000 | +0.00000 | 0 |
| mass/s4d-s4d-s42 | 34 | 0.8234 | 0.8234 | +0.00000 | +0.00000 | +0.00000 | 0 |
| mass/s4d-tf-s42 | 34 | 0.8157 | 0.8157 | +0.00000 | +0.00000 | +0.00000 | 0 |
| mass/slstm-gru-s42 | 34 | 0.8208 | 0.8208 | +0.00000 | +0.00000 | +0.00000 | 0 |
| mass/slstm-tf-s42 | 34 | 0.8257 | 0.8257 | +0.00000 | +0.00000 | +0.00000 | 0 |
| mass/tf-gru-s42 | 34 | 0.8152 | 0.8152 | +0.00000 | +0.00000 | +0.00000 | 0 |
| mass/tf-tf-s42 | 34 | 0.8182 | 0.8182 | +0.00000 | +0.00000 | +0.00000 | 0 |
| shhs/lstm-gru-s42 | 1532 | 0.8219 | 0.8219 | +0.00000 | +0.00000 | +0.00000 | 0 |
| shhs/lstm-mamba-s42 | 1532 | 0.8217 | 0.8217 | +0.00000 | +0.00000 | +0.00000 | 0 |
| shhs/lstm-mlstm-s42 | 1532 | 0.8221 | 0.8221 | +0.00000 | +0.00000 | +0.00000 | 0 |
| shhs/lstm-s4d-s42 | 1532 | 0.8208 | 0.8208 | +0.00000 | +0.00000 | +0.00000 | 0 |
| shhs/lstm-slstm-s42 | 1532 | 0.8238 | 0.8238 | +0.00000 | +0.00000 | +0.00000 | 0 |
| shhs/lstm-tcn-s42 | 1532 | 0.8217 | 0.8217 | +0.00000 | +0.00000 | +0.00000 | 0 |
| shhs/lstm-tf-s42 | 1532 | 0.8220 | 0.8220 | +0.00000 | +0.00000 | +0.00000 | 0 |
| shhs/mamba-gru-s42 | 1532 | 0.8256 | 0.8256 | +0.00000 | +0.00000 | +0.00000 | 0 |
| shhs/mamba-mamba-s42 | 1532 | 0.8248 | 0.8248 | +0.00000 | +0.00000 | +0.00000 | 0 |
| shhs/mlstm-gru-s42 | 1532 | 0.8242 | 0.8242 | +0.00000 | +0.00000 | +0.00000 | 0 |
| shhs/mlstm-mlstm-s42 | 1532 | 0.8263 | 0.8263 | +0.00000 | +0.00000 | +0.00000 | 0 |
| shhs/patch-gru-s42 | 1532 | 0.8134 | 0.8134 | +0.00000 | +0.00000 | +0.00000 | 0 |
| shhs/rawcnn-gru-s42 | 1532 | 0.8176 | 0.8176 | +0.00000 | +0.00000 | +0.00000 | 0 |
| shhs/rawcnn-tcn-s42 | 1532 | 0.8149 | 0.8149 | +0.00000 | +0.00000 | +0.00000 | 0 |
| shhs/s4d-gru-s42 | 1532 | 0.8253 | 0.8253 | +0.00000 | +0.00000 | +0.00000 | 0 |
| shhs/s4d-s4d-s42 | 1532 | 0.8260 | 0.8260 | +0.00000 | +0.00000 | +0.00000 | 0 |
| shhs/s4d-tf-s42 | 1532 | 0.8243 | 0.8243 | +0.00000 | +0.00000 | +0.00000 | 0 |
| shhs/slstm-gru-s42 | 1532 | 0.8269 | 0.8269 | +0.00000 | +0.00000 | +0.00000 | 0 |
| shhs/slstm-tf-s42 | 1532 | 0.8273 | 0.8273 | +0.00000 | +0.00000 | +0.00000 | 0 |
| shhs/tf-gru-s42 | 1532 | 0.8245 | 0.8245 | +0.00000 | +0.00000 | +0.00000 | 0 |
| shhs/tf-tf-s42 | 1532 | 0.8258 | 0.8258 | +0.00000 | +0.00000 | +0.00000 | 0 |

Complete (44 members, every test night, same scored epochs): True.

Batched re-run (same windows, batched across the L offsets) of a member done unbatched: mass/lstm-gru-s42 κ 0.82037 vs 0.82037, identical metrics True.

## Spot check, eval-only cohorts (outside the gate)

| member | cohort | nights pub / v2 | published κ | v2 κ | Δκ | Δepochs |
|---|---|---|---:|---:|---:|---:|
| mass/lstm-gru-s42 | ccshs | 300 / 504 | 0.7775 | 0.7781 | +0.00055 | 227077 |
| mass/lstm-gru-s42 | dcsm | 255 / 255 | 0.6948 | 0.6948 | +0.00000 | 0 |
| mass/lstm-gru-s42 | dreams | 18 / 18 | 0.5664 | 0.5664 | +0.00000 | 0 |
| mass/lstm-gru-s42 | hmc | 151 / 151 | 0.5555 | 0.5555 | +0.00000 | 0 |
| mass/lstm-gru-s42 | hpap | 233 / 233 | 0.7122 | 0.7122 | +0.00000 | 0 |
| mass/tf-tf-s42 | ccshs | 300 / 504 | 0.7933 | 0.7924 | -0.00095 | 227077 |
| mass/tf-tf-s42 | dcsm | 255 / 255 | 0.6809 | 0.6809 | +0.00000 | 0 |
| mass/tf-tf-s42 | dreams | 18 / 18 | 0.5906 | 0.5924 | +0.00178 | 0 |
| mass/tf-tf-s42 | hmc | 151 / 151 | 0.5571 | 0.5571 | +0.00000 | 0 |
| mass/tf-tf-s42 | hpap | 233 / 233 | 0.7067 | 0.7067 | +0.00000 | 0 |
| shhs/lstm-gru-s42 | ccshs | 300 / 504 | 0.8073 | 0.8088 | +0.00156 | 227077 |
| shhs/lstm-gru-s42 | dcsm | 255 / 255 | 0.8109 | 0.8109 | +0.00000 | 0 |
| shhs/lstm-gru-s42 | dreams | 18 / 18 | 0.3280 | 0.3280 | +0.00000 | 0 |
| shhs/lstm-gru-s42 | hmc | 151 / 151 | 0.6834 | 0.6834 | +0.00000 | 0 |
| shhs/lstm-gru-s42 | hpap | 233 / 233 | 0.6206 | 0.6206 | +0.00000 | 0 |
| shhs/tf-tf-s42 | ccshs | 300 / 504 | 0.7226 | 0.7206 | -0.00199 | 227077 |
| shhs/tf-tf-s42 | dcsm | 255 / 255 | 0.7564 | 0.7564 | +0.00000 | 0 |
| shhs/tf-tf-s42 | dreams | 18 / 18 | 0.3847 | 0.3827 | -0.00200 | 0 |
| shhs/tf-tf-s42 | hmc | 151 / 151 | 0.5852 | 0.5852 | +0.00000 | 0 |
| shhs/tf-tf-s42 | hpap | 233 / 233 | 0.5981 | 0.5981 | +0.00000 | 0 |

Reading the spot check: dcsm, dreams, hmc and hpap have the same nights and scored epochs as
the published evaluation, and every row is within |Δκ| ≤ 0.002; only tf-tf on dreams is not
below 1e-4 (cause not investigated). ccshs differs in the night set, not in the protocol: it was
published on 300 of the 504 nights now in cache v2. Results on the Alzheimer, Parkinson
and LSEC cohorts are not published, as in the model cards.

Aggregate table: `reports/parity/z5_kappa_parity.json`. Reproduce with
`scripts/cluster/z5_kappa_parity.py` (job script `scripts/cluster/z5_kappa_parity.sbatch`).
