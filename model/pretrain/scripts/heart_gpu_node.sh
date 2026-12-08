# shellcheck shell=bash
# =============================================================================
# CMRI_model — GPU node selection: ONE resolver, used by every new GPU job
# =============================================================================
# Sourced by:
#   scripts/cmri_model_arm_lib.sh      (CMRI_model-Ugi and CMRI_model-Ugi-LNPDB)
#   scripts/verify_cmri_model_hpc.sh   (--submit mode)
#
# POLICY FOR NEW GPU WORK
#   Every NEW CMRI_model job that requests a GPU must get its node selection
#   from here -- source this file and append "${CMRI_GPU_NODE_FLAGS[@]}" to the
#   sbatch command -- rather than writing a #SBATCH --nodelist line. A static
#   header pin cannot be overridden without also passing --exclude, and Slurm
#   accepts that contradictory pair by leaving the job pending forever. There
#   are currently no GPU-dependent evaluation jobs; when one is added it uses
#   this resolver, and tests/test_cmri_model_scripts.py enforces that.
#
#   Exceptions, deliberately left alone:
#     * the protected General pretraining launchers and their CMRI_model-named
#       wrappers -- General pretraining is NOT rerun, and each wrapper must
#       mirror its engine's #SBATCH block byte for byte;
#     * scripts/check_h200_cuda.sbatch -- the node-health probe, which must be
#       able to target ANY node (pass --nodelist on its sbatch command line);
#     * scripts/continual_pilot_h200.sbatch and scripts/submit_heart_pilot.sh
#       -- historical pilot infrastructure, byte-identical to the authorised
#       HEART_H200_gpu05_fix reference package, which already excludes
#       cmri-gpu04;
#     * the lipid_04 library stage, whose node lives in config/heart_v2.yaml
#       because that file is the single source of resource truth for the
#       library pipeline (now also cmri-gpu05).
#
# WHY A DEFAULT NODE EXISTS
#   The CMRI H200 CUDA diagnostic SUCCEEDED on cmri-gpu05 and FAILED on
#   cmri-gpu04. cmri-gpu05 is therefore the default for all NEW GPU work.
#   This is a historical observation, not a permanent property of the
#   hardware: node state changes with driver and firmware updates. Recheck
#   with scripts/verify_cmri_model_hpc.sh instead of trusting this default
#   forever -- check 2 runs the real fp16 matmul that failed, and records the
#   node it ran on.
#
# PRECEDENCE (highest first)
#   1. CMRI_GPU_NODELIST   -- pin to these node(s); the default is not applied
#   2. CMRI_GPU_EXCLUDE    -- avoid these node(s); the default is NOT applied,
#                             because pinning and excluding at the same time is
#                             how you build an unsatisfiable request
#   3. CMRI_GPU_DEFAULT_NODE (default cmri-gpu05)
#   4. nothing -- the scheduler chooses
#
#   Setting BOTH CMRI_GPU_NODELIST and CMRI_GPU_EXCLUDE is refused: Slurm would
#   receive two node-selection constraints and a contradiction between them
#   leaves the job pending forever instead of failing loudly.
#
#   To hand the choice back to the scheduler, set the nodelist to one of
#   auto | any | scheduler | none, or set CMRI_GPU_DEFAULT_NODE= (empty).
# =============================================================================

# The default node for every NEW CMRI_model GPU job. Override per-run.
CMRI_GPU_DEFAULT_NODE="${CMRI_GPU_DEFAULT_NODE-cmri-gpu05}"

# Fallback logger/abort so this file is usable on its own (the arm library
# defines richer versions before sourcing; do not clobber them).
if ! declare -F cmri_die >/dev/null 2>&1; then
    cmri_die() { echo "ERROR: $*" >&2; exit 2; }
fi
if ! declare -F cmri_log >/dev/null 2>&1; then
    cmri_log() { echo "  $*"; }
fi

# Resolve node selection into Slurm flags.
#   sets CMRI_GPU_NODE_FLAGS  (array, possibly empty) -- append to the sbatch command
#   sets CMRI_GPU_NODE_SOURCE (string)                -- for the plan banner / report
#   sets CMRI_GPU_NODE_EFFECTIVE (string)             -- the pinned node(s), or ""
cmri_resolve_gpu_node() {
    CMRI_GPU_NODE_FLAGS=()
    CMRI_GPU_NODE_EFFECTIVE=""
    local nl="${CMRI_GPU_NODELIST:-}" ex="${CMRI_GPU_EXCLUDE:-}"

    if [ -n "$nl" ] && [ -n "$ex" ]; then
        cmri_die "set CMRI_GPU_NODELIST or CMRI_GPU_EXCLUDE, not both" \
                 "(got nodelist='$nl' exclude='$ex'). Two node constraints can" \
                 "contradict each other, and Slurm answers a contradiction by" \
                 "leaving the job pending forever."
    fi

    if [ -n "$nl" ]; then
        case "$(printf '%s' "$nl" | tr '[:upper:]' '[:lower:]')" in
            auto|any|scheduler|none)
                CMRI_GPU_NODE_SOURCE="scheduler chooses (CMRI_GPU_NODELIST=$nl)"
                return 0
                ;;
        esac
        CMRI_GPU_NODE_FLAGS+=("--nodelist=$nl")
        CMRI_GPU_NODE_EFFECTIVE="$nl"
        CMRI_GPU_NODE_SOURCE="explicit override CMRI_GPU_NODELIST=$nl"
        return 0
    fi

    if [ -n "$ex" ]; then
        CMRI_GPU_NODE_FLAGS+=("--exclude=$ex")
        CMRI_GPU_NODE_SOURCE="explicit override CMRI_GPU_EXCLUDE=$ex (default node ${CMRI_GPU_DEFAULT_NODE:-<none>} NOT applied)"
        return 0
    fi

    if [ -n "${CMRI_GPU_DEFAULT_NODE:-}" ]; then
        CMRI_GPU_NODE_FLAGS+=("--nodelist=$CMRI_GPU_DEFAULT_NODE")
        CMRI_GPU_NODE_EFFECTIVE="$CMRI_GPU_DEFAULT_NODE"
        CMRI_GPU_NODE_SOURCE="default CMRI_GPU_DEFAULT_NODE=$CMRI_GPU_DEFAULT_NODE (H200 CUDA diagnostic passed here)"
        return 0
    fi

    CMRI_GPU_NODE_SOURCE="scheduler chooses (no default, no override)"
    return 0
}

# Refuse a request that pins and excludes the same node. Used where a
# #SBATCH header already carries --nodelist and the caller adds --exclude on
# the command line: Slurm applies BOTH, and the job then never starts.
#   $1 = effective nodelist (may be empty)   $2 = exclude list (may be empty)
cmri_assert_node_satisfiable() {
    local nodelist="${1:-}" exclude="${2:-}"
    [ -n "$nodelist" ] && [ -n "$exclude" ] || return 0
    local n e
    for n in ${nodelist//,/ }; do
        for e in ${exclude//,/ }; do
            if [ "$n" = "$e" ]; then
                cmri_die "node '$n' is both requested and excluded" \
                         "(nodelist='$nodelist' exclude='$exclude'). Slurm would" \
                         "accept this and leave the job pending forever."
            fi
        done
    done
    return 0
}

# One line for the plan banner and the verification report.
cmri_gpu_node_describe() {
    printf 'gpu_node                   %s\n' "${CMRI_GPU_NODE_SOURCE:-<unresolved>}"
    printf 'gpu_node_flags             %s\n' \
        "$([ "${#CMRI_GPU_NODE_FLAGS[@]}" -gt 0 ] && printf '%s ' "${CMRI_GPU_NODE_FLAGS[@]}" || printf '<none: scheduler chooses>')"
}
