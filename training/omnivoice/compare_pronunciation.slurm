#!/bin/bash -l
#SBATCH --job-name=frs-pronunciation
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=frs-pronunciation-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module purge
module load Python/3.13.5-GCCcore-14.3.0
source "${OMNIVOICE_VENV:-$HOME/.venvs/frs-omnivoice}/bin/activate"

export HF_HOME="${HF_HOME:-/scratch/$USER/frs-hf}"
export OMP_NUM_THREADS=1
export OMNIVOICE_RUN_DIR="${1:?Pass the completed OmniVoice run directory as the first argument.}"
shift

python training/omnivoice/scripts/compare_pronunciation.py \
    --output "$OMNIVOICE_RUN_DIR/pronunciation-$SLURM_JOB_ID" "$@"
