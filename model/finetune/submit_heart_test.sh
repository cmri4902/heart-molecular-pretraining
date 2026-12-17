#!/bin/bash -l
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
set -euo pipefail
REPO=/home/ypan/heart_liver/model_train/heart-molecular-pretraining
RUN=/project/yli4/ypan/runs/h200/finetune/heart-ft-v1
[[ $# -eq 1 && ( "$1" == replay || "$1" == test ) ]] || { echo 'Usage: sbatch submit_heart_test.sh replay|test'; exit 2; }
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate heart_gpu
export PYTHONPATH="$HOME/heart_liver/model_train/third_party/Uni-Core:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "$REPO"
extra=()
if [[ "$1" == replay ]]; then extra+=(--replay-only); fi
exec python -u model/finetune/evaluate_heart_test.py --run "$RUN" --output "$RUN/holdout_${1}_${SLURM_JOB_ID}" "${extra[@]}"
