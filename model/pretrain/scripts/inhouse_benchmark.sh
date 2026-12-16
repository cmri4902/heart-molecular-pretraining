#!/bin/bash -l
# Separate launcher: existing evaluate_pretrained.sh is untouched.
set -euo pipefail
ROOT=/project/yli4/ypan
LIB="$ROOT/lipid_library/inhouse_representation_v1"
OUT="$ROOT/evaluation/inhouse"
DEFAULT_EXCEL="$ROOT/lipid_library/input/inhouse_lipids_1056_log2.xlsx"
usage() {
    cat <<'EOF'
Usage (from repository root):
  bash model/pretrain/scripts/inhouse_benchmark.sh prepare [absolute_excel_path]
  bash model/pretrain/scripts/inhouse_benchmark.sh eval [256|400] [1|2|3]
Default eval: 400 atoms, sample seed 1. Repeat prepare resumes a matching partial build.
Optional HEART_INHOUSE_FORWARD_VIEWS=16 (encoder microbatch, NOT contrastive batch size).
EOF
}
if [[ "${1:-}" == --worker ]]; then
    [[ $# -eq 5 && -n "${SLURM_JOB_ID:-}" ]] || exit 2
    repo=$2; mode=$3; x=$4; y=$5
    cd "$repo"
    module load miniconda3
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate heart_gpu
    py="$HOME/.conda/envs/heart_gpu/bin/python"
    [[ -x "$py" ]] || { echo "Missing production Python: $py" >&2; exit 1; }
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
    export PYTHONPATH="$HOME/heart_liver/model_train/third_party/Uni-Core:${PYTHONPATH:-}"
    if [[ "$mode" == prepare ]]; then
        exec "$py" -u "$repo/model/pretrain/lipid_library/build_inhouse_library.py" --excel "$x" --out "$LIB" --workers "${SLURM_CPUS_PER_TASK:-16}"
    elif [[ "$mode" == eval ]]; then
        exec "$py" -u "$repo/model/pretrain/tools/evaluate_inhouse.py" --repo "$repo" --library "$LIB" --output-root "$OUT" --max-atoms "$x" --sample-seed "$y" --forward-views "${HEART_INHOUSE_FORWARD_VIEWS:-16}"
    else exit 2; fi
fi
script=$(realpath "${BASH_SOURCE[0]}")
repo=$(cd "$(dirname "$script")/../../.." && pwd -P)
case "${1:-help}" in
    help|-h|--help) usage; exit 0 ;;
    prepare)
        [[ $# -le 2 ]] || { usage >&2; exit 2; }
        excel=$(realpath "${2:-$DEFAULT_EXCEL}")
        [[ -r "$excel" ]] || { echo "Missing Excel: $excel" >&2; exit 1; }
        [[ ! -e "$LIB" ]] || { echo "Completed library already exists: $LIB" >&2; exit 1; }
        name=heart-inhouse-prepare; x=$excel; y=-
        resources=(--cpus-per-task=16 --mem=64G --time=2-00:00:00)
        ;;
    eval)
        [[ $# -le 3 ]] || { usage >&2; exit 2; }
        x=${2:-400}; y=${3:-1}
        [[ "$x" == 256 || "$x" == 400 ]] && [[ "$y" =~ ^[123]$ ]] || { usage >&2; exit 2; }
        [[ -r "$LIB/manifest.json" && -r "$LIB/library/seed$y/valid.lmdb" ]] || { echo 'Complete library preparation first.' >&2; exit 1; }
        [[ -r "$repo/model/pretrain/tools/evaluate_pretrained.py" ]] || { echo 'Missing existing evaluator.' >&2; exit 1; }
        name="heart-inhouse-a${x}-s${y}"
        resources=(--partition=gpu --nodes=1 --ntasks=1 --gres=gpu:h200:1 --cpus-per-task=16 --mem=200G --time=04:00:00)
        ;;
    *) usage >&2; exit 2 ;;
esac
mkdir -p "$OUT/slurm"
job=$(sbatch --parsable --export=ALL "${resources[@]}" --job-name="$name" --chdir="$repo" --output="$OUT/slurm/%x-%j.log" "$script" --worker "$repo" "$1" "$x" "$y")
id=${job%%;*}
echo "Submitted: $id"
echo "Log: $OUT/slurm/$name-$id.log"
if [[ "$1" == eval ]]; then echo "Comparison: $OUT/atoms$x/seed$y/inhouse/$id/comparison.csv"; else echo "Library: $LIB"; fi
