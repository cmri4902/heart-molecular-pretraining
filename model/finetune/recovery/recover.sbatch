#!/usr/bin/env bash
#SBATCH --job-name=heart-ft-reconstruct
#SBATCH --cpus-per-task=24
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=heart-ft-reconstruct-%j.out
#SBATCH --error=heart-ft-reconstruct-%j.err
set -euo pipefail
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
ROOT=${ROOT:-/project/yli4/ypan/lipid_library}
EXCEL=${EXCEL:-$ROOT/input/inhouse_lipids_1056_log2.xlsx}
OUT=${OUT:-$ROOT/inhouse_finetune_v2}
PYTHON=${PYTHON:-$HOME/.conda/envs/heart_gpu/bin/python}
SCRIPT=${RECOVERY_SCRIPT:-$SLURM_SUBMIT_DIR/prepare_recovery.py}
test -x "$PYTHON"
test -f "$SCRIPT"
test -f "$EXCEL"
rc=0
"$PYTHON" -u "$SCRIPT" run --excel "$EXCEL" --out "$OUT" --workers "$SLURM_CPUS_PER_TASK" || rc=$?
# Exit 2 means the data remain intact but at least one sample is not fully 3D-ready.
if [[ $rc == 0 || $rc == 2 ]]; then
    "$PYTHON" -u "$SCRIPT" audit --excel "$EXCEL" --out "$OUT" || exit $?
fi
exit "$rc"
