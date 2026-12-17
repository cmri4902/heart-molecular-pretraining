#!/bin/bash -l
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
set -euo pipefail
REPO=/home/ypan/heart_liver/model_train/heart-molecular-pretraining
PROJECT=/project/yli4/ypan
DATA="$PROJECT/lipid_library/inhouse_benchmark_v2"
SCRIPT="$REPO/model/finetune/finetune_heart.py"
OUTBASE="$PROJECT/runs/h200/finetune"
ARMS=(general model_a model_b)
BATCH=${HEART_FT_BATCH:-8}
ACCUM=${HEART_FT_ACCUM:-4}
VIEWS=${HEART_FT_VIEWS:-8}
EPOCHS=${HEART_FT_EPOCHS:-32}
CAP=${HEART_FT_MAX_ATOMS:-}
COMMON=(--repo "$REPO" --dataset "$DATA" --batch-size "$BATCH" --accumulation "$ACCUM" --view-batch "$VIEWS" --epochs "$EPOCHS")
if [[ -n "$CAP" ]]; then COMMON+=(--max-atoms "$CAP"); fi

if [[ "${1:-}" == --worker ]]; then
    [[ -n "${SLURM_JOB_ID:-}" && $# == 3 ]] || exit 2
    mode=$2; root=$3
    sha256sum -c "$root/script_sha256.txt"
    module load miniconda3
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate heart_gpu
    export PYTHONPATH="$HOME/heart_liver/model_train/third_party/Uni-Core:${PYTHONPATH:-}"
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
    cd "$REPO"
    if [[ "$mode" == smoke ]]; then
        for arm in "${ARMS[@]}"; do
            python -u "$SCRIPT" "${COMMON[@]}" --arm "$arm" --fold 1 --smoke --output "$root/smoke/$arm"
        done
        python - "$root" <<'PY'
import json, sys
from pathlib import Path
r=Path(sys.argv[1])/'smoke'
arm=['general','model_a','model_b']
s=[json.loads((r/a/'signature.json').read_text()) for a in arm]
if not s[0]==s[1]==s[2]:
    raise RuntimeError(f'Architecture/preprocessing mismatch: {dict(zip(arm,s))}')
assert all((r/a/'smoke_pass.json').is_file() for a in arm)
(r/'ALL_PASSED').write_text('Three smoke tests passed; matching signatures\n')
PY
    elif [[ "$mode" == cv ]]; then
        [[ -f "$root/smoke/ALL_PASSED" ]] || { echo 'Smoke gate missing'; exit 1; }
        i=${SLURM_ARRAY_TASK_ID:?Missing array index}
        arm=${ARMS[$((i/5))]}; fold=$((i%5+1))
        exec python -u "$SCRIPT" "${COMMON[@]}" --arm "$arm" --fold "$fold" --output "$root/cv/$arm/fold_$fold"
    else
        exit 2
    fi
    exit 0
fi
[[ $# -eq 1 && "$1" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || { echo "Usage: bash $0 RUN_NAME"; exit 2; }
root="$OUTBASE/$1"
[[ -f "$DATA/manifest.json" && -f "$SCRIPT" ]] || { echo 'Prepare dataset and install trainer first'; exit 1; }
[[ -f "$PROJECT/runs/h200/full/heart-h200-b448-v1/checkpoint_best.pt" ]] || exit 1
for arm in CMRI_model-continual-ugi-v2 CMRI_model-continual-ugi-lnpdb-v2-ckpt-gbf-v2; do
    [[ -r "$PROJECT/runs/h200/CMRI_model/arms/$arm/checkpoint_best.pt" ]] || { echo "Missing checkpoint: $arm"; exit 1; }
done
[[ ! -e "$root" ]] || { echo "Run already exists: $root"; exit 1; }
mkdir -p "$OUTBASE"
mkdir "$root"
mkdir "$root/logs"
# Freeze script and split checksums for provenance. Code under the repo must not
# change while queued/running; worker verifies script hashes before training.
sha256sum "$SCRIPT" "$(realpath "$0")" > "$root/script_sha256.txt"
# Slurm exports the same settings into both submissions.
export HEART_FT_BATCH="$BATCH" HEART_FT_ACCUM="$ACCUM" HEART_FT_VIEWS="$VIEWS" HEART_FT_EPOCHS="$EPOCHS" HEART_FT_MAX_ATOMS="$CAP"
self=$(realpath "$0")
smoke=$(sbatch --parsable --export=ALL --time=02:00:00 --job-name=heart-ft-smoke --output="$root/logs/smoke-%j.log" "$self" --worker smoke "$root")
smoke=${smoke%%;*}
echo "Smoke job: $smoke"
cv=$(sbatch --parsable --export=ALL --dependency="afterok:$smoke" --kill-on-invalid-dep=yes --array="0-14%${HEART_FT_CONCURRENCY:-3}" --time="${HEART_FT_WALLTIME:-1-00:00:00}" --job-name=heart-ft-cv --output="$root/logs/cv-%A_%a.log" "$self" --worker cv "$root")
echo "CV array: ${cv%%;*} (15 tasks; starts only after smoke success)"
echo "Output: $root"
