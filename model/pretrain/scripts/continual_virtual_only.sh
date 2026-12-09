#!/bin/bash
# =============================================================================
# CMRI_model continual pretraining — ARM A
#
#     model display name : CMRI_model-Ugi
#     run name           : CMRI_model-continual-ugi-v2
#     lipid source       : the virtual Ugi library (LUMI-lab-derived building
#                          blocks, enumerated and QC'd by this project) --
#                          100% OF THE LIPID STREAM, and 1 - p_general of all
#                          presentations (~61.67% with the historical counts)
#     LNPDB              : NONE. The script refuses CMRI_LNPDB_SPLITS so LNPDB
#                          cannot leak into the virtual-library-only arm.
#     general replay     : p_general of ALL presentations (~38.33%), DERIVED
#                          from the LUMI-lab reference data weights (general
#                          0.5, virtual 1.0) and the MEASURED training-eligible
#                          record counts. Never hardcoded, never defaulted.
#                          IDENTICAL in arm B -- LNPDB replaces only virtual
#                          presentations, so General exposure is matched.
#
# This is one of the two independent entry points for the controlled
# experiment "virtual library alone versus the same virtual library augmented
# with LNPDB". Its partner is continual_virtual_lnpdb.sh (arm B). Both
# initialise from the SAME protected H200 General checkpoint and use matched
# training configurations; the ONLY intended difference is the LNPDB
# presentation fraction (0.00 here, 0.05 there), which is taken from the
# virtual Ugi share and NOT from General replay.
#
# This follows the LUMI-lab three-stage framework: general pretraining, then
# lipid-domain continual pretraining WITH General replay, then supervised
# fine-tuning. "Ugi" names the lipid-domain intervention, not an absence of
# replay.
#
# CHECK-ONLY BY DEFAULT. Nothing is submitted without BOTH `--submit` and
# CMRI_CONFIRM_SUBMIT=1 in the environment. This script never calls sbatch on
# its own and never launches training.
#
#   bash scripts/continual_virtual_only.sh                 # render + validate
#   bash scripts/continual_virtual_only.sh --dry-run       # + login pre-flight
#   bash scripts/continual_virtual_only.sh --compare       # matched-config diff
#   bash scripts/continual_virtual_only.sh --smoke 200     # plan a smoke run
#   CMRI_CONFIRM_SUBMIT=1 bash scripts/continual_virtual_only.sh --submit
#
# `--help` lists every environment variable.
# =============================================================================
set -eo pipefail

CMRI_ARM_SCRIPT="${BASH_SOURCE[0]}"
. "$(dirname "$CMRI_ARM_SCRIPT")/heart_continual_arm_lib.sh"

CMRI_ARM="A"
CMRI_MODEL_NAME="CMRI_model-Ugi"
CMRI_RUN_NAME="CMRI_model-continual-ugi-v2"
CMRI_LNPDB_FRACTION="0.0"

cmri_arm_parse "$@"
cmri_arm_resolve
cmri_arm_hashes

if [ "$CMRI_COMPARE" = "1" ]; then
    cmri_arm_compare
    exit 0
fi

cmri_arm_print_plan
cmri_arm_build_command

echo "--- matched configuration fingerprint ---"
cmri_arm_fingerprint

cmri_arm_preflight
cmri_arm_print_command
cmri_arm_finish
