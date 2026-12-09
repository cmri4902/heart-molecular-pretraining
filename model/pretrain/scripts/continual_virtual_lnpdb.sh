#!/bin/bash
# =============================================================================
# CMRI_model continual pretraining — ARM B
#
#     model display name : CMRI_model-Ugi-LNPDB
#     run name           : CMRI_model-continual-ugi-lnpdb-v2
#     LNPDB              : 5% of ALL MOLECULE PRESENTATIONS -- 22 or 23 of
#                          every 448 molecules. NOT a LUMI per-epoch data
#                          weight, NOT 5% of the lipid stream, and NOT the
#                          historical pilot's "5% within the lipid stream"
#     lipid source       : the virtual Ugi library at 0.95 - p_general of all
#                          presentations (~56.67% with the historical counts)
#     general replay     : p_general of ALL presentations (~38.33%), DERIVED
#                          from the LUMI-lab reference data weights (general
#                          0.5, virtual 1.0) and the MEASURED training-eligible
#                          record counts. Never hardcoded, never defaulted.
#                          IDENTICAL to arm A: the 5% LNPDB is taken from the
#                          VIRTUAL share, so General exposure is matched.
#
# The 5% LNPDB intervention is a PREDEFINED EXPERIMENTAL CHOICE by the
# researcher, not an established optimal ratio. It is REPLACEMENT AT A FIXED TRAINING BUDGET: arm B
# sees 4,480,000 LNPDB presentations instead of 4,480,000 virtual Ugi
# presentations and does not train for longer than arm A.
#
# If LNPDB data is missing, incomplete, or fails QC, this script STOPS and
# reports the blocker. It never lowers the 5% automatically, never raises the
# training budget to compensate, and never substitutes another source.
#
# CHECK-ONLY BY DEFAULT. Nothing is submitted without BOTH `--submit` and
# CMRI_CONFIRM_SUBMIT=1 in the environment.
#
#   CMRI_LNPDB_SPLITS=/project/yli4/ypan/lipid_library/lnpdb_heart/lmdb_full/splits.json \
#     bash scripts/continual_virtual_lnpdb.sh
#   ... --dry-run | --compare | --smoke 200 | --submit
#
# `--help` lists every environment variable.
# =============================================================================
set -eo pipefail

CMRI_ARM_SCRIPT="${BASH_SOURCE[0]}"
. "$(dirname "$CMRI_ARM_SCRIPT")/heart_continual_arm_lib.sh"

CMRI_ARM="B"
CMRI_MODEL_NAME="CMRI_model-Ugi-LNPDB"
CMRI_RUN_NAME="CMRI_model-continual-ugi-lnpdb-v2"
CMRI_LNPDB_FRACTION="${CMRI_LNPDB_FRACTION:-0.05}"

export CMRI_LNPDB_SPLITS="${CMRI_LNPDB_SPLITS:-/project/yli4/ypan/lipid_library/lnpdb_heart/lmdb_full/splits.json}"

cmri_arm_parse "$@"

# The design default is 5%. Any other value is a recorded scientific decision,
# never an automatic adjustment to data availability.
if [ "$CMRI_LNPDB_FRACTION" != "0.05" ]; then
    cmri_warn "CMRI_LNPDB_FRACTION=$CMRI_LNPDB_FRACTION differs from the agreed production default 0.05. This must be a deliberate, documented sensitivity study with its own run name -- not a reaction to data readiness."
    case "$CMRI_RUN_NAME" in
        *-f*) ;;
        *) CMRI_RUN_NAME="${CMRI_RUN_NAME}-f${CMRI_LNPDB_FRACTION}" ;;
    esac
fi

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
