# Retraining a zoo member

The zoo trains with physioex's step engine (`Trainer.fit`, C5) and one recipe per stage
(`physioex_zoo.recipes`). The recipe holds what is model-specific: inputs, loss, parameter
groups, occlusion, evaluation variants.

| stage | recipe | trains |
|---|---|---|
| S1 | `S1Recipe` | one single-channel branch (EEG, EOG or EMG) |
| S2 | `S2Recipe` | connections + fused head, branches frozen (lr 1e-3) |
| S3 | `S3Recipe` | whole model from S2: new parameters 1e-4, branches 1e-5, warmup + cosine, optional L2-SP |
| WN | `WholeNightRecipe` | whole-night sequence level on top of S3 |

## Commands

```bash
M=mass/lstm-gru-s42
# S1: one branch per modality, into runs/EEG, runs/EOG, runs/EMG (the folder names S2 reads)
for C in EEG EOG EMG; do
  physioex-zoo train --member $M --stage S1 --modality $C --protocol reg123 --out runs/$C
done
# S2 from the three S1 branches. --kappa = test kappa of each S1 branch (occlusion probabilities);
# without it (and without --no-occlusion) the command stops with an error.
physioex-zoo train --member $M --stage S2 --branches runs --kappa EEG=0.78 EOG=0.74 EMG=0.42 --out runs/S2
# S3 from the S2 checkpoint
physioex-zoo train --member $M --stage S3 --init runs/S2 --kappa EEG=0.78 EOG=0.74 EMG=0.42 --out runs/S3
# evaluation (voting over windows of the member's L, every modality subset)
physioex-zoo eval --member $M --stage S3 --ckpt runs/S3/best.pt
```

The kappa values above are placeholders: use the ones of your S1 runs.

S1 protocols (`physioex_zoo.recipes.PROTOCOLS`): the CLI applies the protocol's learning rate,
weight decay, Adam epsilon, batch size, stride or random-offset sampler, schedule, validation
period, selection, patience and minimum validations; `proof` adds AdamW with 10x weight decay on
the first LSTM input weights, class-weighted CE and gradient clipping at 5. `phan` and `reg1`
count patience in passes, which `Trainer.fit` does not do: the CLI refuses them unless
`--patience N` (in validations) is given.

`--stage WN` (whole-night level, `WholeNightNet`) works only on ChannelNet-based S3 models: the
published members have ZooChannel branches, and the CLI stops with an error for them.

Data come from the physioex cache v2 (`$PHYSIOEX_CACHE_DIR/v2`, or `--v2-root`) with the published
split (`--split mass_fold0` or `shhs1`, downloaded by `physioex_zoo.data.load_split`).

## Options of the original loops

| original | `Trainer.fit` / recipe |
|---|---|
| `--patience`, `--min-vals`, `--val-every`, `--select` | `patience`, `min_vals`, `val_every`, `select` |
| `--minutes` (wall-clock budget) | `max_minutes` |
| hourly `last.pt` | `checkpoint_every_minutes=60` |
| `--suspend-minutes`, `--resume` | `suspend_minutes`, `resume=True` |
| occlusion, `--aux` | `on_batch` (occlusion mask), `loss` (aux CE weight) |
| frozen branches (S2), branch lr (S3) | `param_groups` |
| `--l2sp` | `S3Recipe(l2sp=...)` (`regularizer`) |
| voting test with modality subsets | `evaluate_recipe(..., voting_L=L)` over `eval_variants()` |
| non-finite gradient skip | `nonfinite="skip"` |

## Equivalence with the original loop

`physioex_zoo.recipes.equivalence.run_stage` runs the original step loop (transcribed in
`physioex_zoo.recipes.reference`) and `Trainer.fit` + recipe from the same initialisation on the
same batches and compares losses and weights. The reference is a hand transcription of the
original steps, not the fork's code itself, so the gate shows that the engine reproduces the
transcription. The transcription is checked against physioex-channelnet `39-zoo` 5e2f1c2 by an
AST-normalised diff, `reports/parity/z4b_reference_diff.txt`: the only differences are variable
names, batch unpacking, the logging of skipped steps and the `proof` clip at 5 (applied by the CLI
as `grad_clip=5.0`). Both sides draw occlusion with `physioex_zoo.fusion.sample_occlusion`, which
is identical to the fork's function. `tests/test_recipes.py` runs it on CPU (2 steps);
`scripts/cluster/z4b_equivalence.py` runs 20 steps on MASS on a GPU and writes
`reports/parity/z4b_trainer_equivalence.json`.
