#!/bin/bash
# Partition, account and GPU type are cluster settings: pass them at submission,
#   sbatch -p <partition> -A <account> --gpus-per-node=<gpu>:1 ...
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --time=01:00:00
#SBATCH --job-name=zoo15-z4b
# Z4b equivalence gate, 20 steps per stage (xmai-lab/physioex-model-zoo#15). No training beyond that.
# Usage: sbatch -o <OUT>/%x_%j.out --export=ALL,W=<work dir>,OUT=<run folder>,V2=<cache v2 root> z4b_equivalence.sbatch
# W holds zoo/ (this repo) and site/ (physioex cache-v2 checkout + physioex_zoo on PYTHONPATH).
set -euo pipefail
export PYTHONPATH=$W/site:$W/zoo/src OMP_NUM_THREADS=24 CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=${PY:-python}
cd $W
$PY zoo/scripts/cluster/z4b_equivalence.py --v2-root "$V2" --out "$OUT" --report "$OUT/z4b_trainer_equivalence.json"
