#!/bin/bash -l
# Submit a frozen HEART benchmark for one validation dataset.
# Place in model/pretrain/scripts/ alongside the existing Slurm launchers.
# From the repository root (defaults to lnpdb when no argument is given):
#   bash model/pretrain/scripts/evaluate_pretrained.sh
#   bash model/pretrain/scripts/evaluate_pretrained.sh lnpdb
#   bash model/pretrain/scripts/evaluate_pretrained.sh ugi
#   bash model/pretrain/scripts/evaluate_pretrained.sh general
# No training, optimizer updates, or new molecular datasets.
# The companion Python file belongs in model/pretrain/tools/.
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
set -euo pipefail

usage() {
    cat <<'USAGE'
Usage: bash model/pretrain/scripts/evaluate_pretrained.sh [lnpdb|ugi|general]
  No argument defaults to lnpdb. Slurm and worker arguments are handled internally.
  lnpdb   : 498 held-out LNPDB molecules (default)
  ugi     : 30,365 held-out Virtual Ugi records
  general : 98,844 held-out General records
Each job evaluates General, Model A and Model B sequentially, using the same
Model B continual configuration (448 molecules per batch) and frozen weights.
Optional: HEART_EVAL_TIME=HH:MM:SS overrides the Slurm walltime request.
USAGE
}

case "${1:-lnpdb}" in
    -h|--help) usage; exit 0 ;;
    lnpdb) dataset=lnpdb; walltime=04:00:00 ;;
    ugi) dataset=ugi; walltime=1-00:00:00 ;;
    general) dataset=general; walltime=2-00:00:00 ;;
    *) usage >&2; exit 2 ;;
esac

if [[ "${2:-}" == --worker ]]; then
    # Slurm copies this script to a spool directory: use the absolute repo
    # path supplied by the submitting process, not BASH_SOURCE in the job.
    [[ $# -eq 4 && -n "${SLURM_JOB_ID:-}" ]] || {
        echo 'ERROR: worker mode is reserved for the submitted Slurm job.' >&2; exit 2;
    }
    repo=$3
    output=$4
    cd "$repo"
    module load miniconda3
    # Initialize conda for this noninteractive batch shell.
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate heart_gpu
    export PYTHONPATH="$HOME/heart_liver/model_train/third_party/Uni-Core:${PYTHONPATH:-}"
    export OMP_NUM_THREADS=1
    export MKL_NUM_THREADS=1
    export PYTHONUNBUFFERED=1
    echo "Job: $SLURM_JOB_ID | Dataset: $dataset | Repository: $repo"
    echo "Results: $output/$dataset/$SLURM_JOB_ID"
    echo 'Frozen evaluation: General, Model A, Model B; batch size 448.'
    exec "$HOME/.conda/envs/heart_gpu/bin/python" -u "$repo/model/pretrain/tools/evaluate_pretrained.py" \
        --dataset "$dataset" --repo "$repo" --output "$output"
fi

[[ $# -le 1 ]] || { usage >&2; exit 2; }
script=$(realpath "${BASH_SOURCE[0]}")
repo=$(cd "$(dirname "$script")/../../.." && pwd -P)
output=/project/yli4/ypan/evaluation/pretrained
evaluator="$repo/model/pretrain/tools/evaluate_pretrained.py"
[[ -f "$evaluator" ]] || {
    echo "ERROR: companion script missing: $evaluator" >&2; exit 1;
}
# Catch the known Model B directory typo before requesting a GPU.
# Do not rename directories or silently edit the companion Python file.
model_b_old='CMRI_model_continual-ugi-lnpdb-v2-ckpt-gbf-v2'
model_b_dir='CMRI_model-continual-ugi-lnpdb-v2-ckpt-gbf-v2'
model_b_checkpoint="/project/yli4/ypan/runs/h200/CMRI_model/arms/$model_b_dir/checkpoint_best.pt"
if grep -Fq -- "$model_b_old" "$evaluator"; then
    echo "ERROR: outdated Model B path in $evaluator" >&2
    echo "Replace $model_b_old with $model_b_dir before submitting." >&2
    exit 1
fi
[[ -r "$model_b_checkpoint" && -f "$model_b_checkpoint" ]] || {
    echo "ERROR: Model B checkpoint missing or unreadable: $model_b_checkpoint" >&2; exit 1;
}
mkdir -p "$output/slurm"
# Request one H200; Python evaluates the three checkpoints sequentially.
# Dataset-specific walltimes are allocation limits, not runtime estimates.
job=$(sbatch --parsable --export=ALL \
    --job-name="heart-eval-$dataset" \
    --time="${HEART_EVAL_TIME:-$walltime}" \
    --chdir="$repo" \
    --output="$output/slurm/%x-%j.log" \
    "$script" "$dataset" --worker "$repo" "$output")
job_id=${job%%;*}
echo "Submitted job: $job_id"
echo "Dataset: $dataset"
echo "Log: $output/slurm/heart-eval-$dataset-$job_id.log"
echo "Comparison: $output/$dataset/$job_id/comparison.csv"
