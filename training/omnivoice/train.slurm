#!/bin/bash -l
#SBATCH --job-name=frs-omnivoice
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=frs-omnivoice-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module purge
module load Python/3.13.5-GCCcore-14.3.0
source "${OMNIVOICE_VENV:-$HOME/.venvs/frs-omnivoice}/bin/activate"

export HF_HOME="${HF_HOME:-/scratch/$USER/frs-hf}"
export OMP_NUM_THREADS=1

bash training/omnivoice/scripts/train.sh "${1:-/scratch/$USER/frs-omnivoice/$SLURM_JOB_ID}" "${@:2}"
