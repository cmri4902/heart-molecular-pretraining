#!/bin/bash
# Model B only: reuse the existing arm contract and launcher unchanged.
# New task and run name; no change to architecture or sampling.
set -eo pipefail
CMRI_ARM_SCRIPT="${BASH_SOURCE[0]}"
. "$(dirname "$CMRI_ARM_SCRIPT")/heart_continual_arm_lib.sh"

CMRI_ARM=B
CMRI_TASK=unimol_contrastive_lipid_sources_ckpt
CMRI_MODEL_NAME=CMRI_model-Ugi-LNPDB-ckpt
CMRI_RUN_NAME=CMRI_model-continual-ugi-lnpdb-v2-ckpt-native
CMRI_LNPDB_FRACTION="${CMRI_LNPDB_FRACTION:-0.05}"
[ "$CMRI_LNPDB_FRACTION" = 0.05 ] || cmri_die 'This experiment requires LNPDB fraction 0.05'

D=/project/yli4/ypan/lipid_library/lnpdb_heart
R="$D/reports/model_b_prepare_20261209T211931560791Z"
export CMRI_LNPDB_SPLITS="${CMRI_LNPDB_SPLITS:-$D/lmdb_qc_min6/splits.json}"
export CMRI_LNPDB_3D_VIEW="${CMRI_LNPDB_3D_VIEW:-$D/lmdb_qc_min6/final_dataset_view.json}"
export CMRI_LNPDB_HOLDOUT="${CMRI_LNPDB_HOLDOUT:-$R/lnpdb_internal_holdout.json}"
export CMRI_LNPDB_IDENTITIES="${CMRI_LNPDB_IDENTITIES:-9709}"

cmri_arm_parse "$@"
cmri_arm_resolve
# Prevent stale terminal values from selecting another experiment or data view.
[ "$CMRI_RUN_SUBDIR" = arms ] || cmri_die 'Use the standard arms directory; run name already isolates this experiment'
[ "$CMRI_BATCH_SIZE" = 448 ] && [ "$CMRI_UPDATE_FREQ" = 1 ] && \
[ "$CMRI_MAX_STEPS" = 200000 ] && [ "$CMRI_N_GPU" = 1 ] || \
    cmri_die 'Expected 448 molecules, update-freq 1, 200000-update horizon, 1 GPU'
[ "$CMRI_VALID" = valid,valid_general,valid_lnpdb ] || cmri_die 'Expected all three validation subsets'
[ "$CMRI_LNPDB_IDENTITIES" = 9709 ] || cmri_die 'Expected 9709 LNPDB training identities'
[ "$CMRI_LNPDB_SPLITS" = "$D/lmdb_qc_min6/splits.json" ] && \
[ "$CMRI_LNPDB_3D_VIEW" = "$D/lmdb_qc_min6/final_dataset_view.json" ] || \
    cmri_die 'Use the finalized min6 dataset and its matching 3D view'
[ -r "$CMRI_LNPDB_3D_VIEW" ] && [ -r "$CMRI_LNPDB_HOLDOUT" ] || \
    cmri_die 'Missing 3D view or internal holdout evidence'
[ -z "${CMRI_EXTRA_TASK_ARGS:-}${CMRI_EXTRA_ENV:-}${HEART_EXTRA_ARGS:-}" ] || \
    cmri_die 'Unexpected extra arguments/environment: use the matched experiment settings'
[ "${HEART_ALLOW_ARG_CHANGE:-0}" != 1 ] || cmri_die 'Resume argument overrides are not allowed here'

cmri_arm_hashes
if [ "$CMRI_COMPARE" = 1 ]; then
    cmri_arm_compare
    exit 0
fi
# A completed smoke directory must not be reused as a fresh memory test.
if [ -n "$CMRI_SMOKE_UPDATES" ] && [ -d "$CMRI_SAVE_DIR" ] && \
   [ -n "$(ls -A "$CMRI_SAVE_DIR")" ]; then
    cmri_die "Smoke output already exists: $CMRI_SAVE_DIR; preserve it and use a reviewed new run name"
fi
cmri_arm_print_plan
cmri_arm_build_command
# Keep the active HPC seven-day continual profile; the guard still checks it.
# Explicit Slurm override is scoped to this new launcher only.
CMRI_SBATCH=("${CMRI_SBATCH[@]:0:$((${#CMRI_SBATCH[@]} - 1))}" --time=7-00:00:00 "$CMRI_LAUNCHER")
echo '--- matched configuration fingerprint ---'
cmri_arm_fingerprint
cmri_arm_preflight
cmri_arm_print_command
cmri_arm_finish
