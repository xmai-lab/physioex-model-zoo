#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --time=01:00:00
#SBATCH --job-name=zoo12-parity
# Z5 kappa parity of published zoo members on cache v2 (xmai-lab/physioex-model-zoo#12). Inference only.
# Usage (partition, account and GPU type are cluster settings: pass them on the command line):
#   sbatch -p <partition> -A <account> --gpus-per-node=<gpu>:1 -o <OUT>/%x_%j.out \
#     --export=ALL,W=...,OUT=...,PY=...,V2_ROOT=... z5_kappa_parity.sbatch --members <member> ... [--recheck ...] [--spot ...]
# Env: W (work dir with zoo/ and site/), OUT (run folder), PY (python of the job venv), V2_ROOT (cache v2 root),
#      BS (batch, default 64).
set -euo pipefail
: "${W:?}" "${OUT:?}" "${PY:?}" "${V2_ROOT:?}"
export PYTHONPATH=$W/site OMP_NUM_THREADS=24
export HF_HUB_CACHE=$W/hf HF_HUB_OFFLINE=1
cd $W
$PY zoo/scripts/cluster/z5_kappa_parity.py "$@" --v2-root $V2_ROOT \
  --out $OUT --max-minutes 52 --bs ${BS:-64}
