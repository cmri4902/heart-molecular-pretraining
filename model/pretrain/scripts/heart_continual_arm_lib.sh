# shellcheck shell=bash
# =============================================================================
# CMRI_model — shared setup for the two continual-pretraining arm entry points
#
#   continual_virtual_only.sh    arm A  CMRI_model-Ugi        virtual Ugi + General replay
#   continual_virtual_lnpdb.sh   arm B  CMRI_model-Ugi-LNPDB   95% Ugi / 5% LNPDB
#
# Sourced (never executed) by those two scripts after they set
# CMRI_ARM / CMRI_RUN_NAME / CMRI_LNPDB_FRACTION. It does NOT reimplement
# training: it assembles the arm-specific arguments and then delegates to the
# proven launcher scripts/continual_pretrain_heart-h200.sh through its
# additive HEART_CONTINUAL_TASK / HEART_RUN_SUBDIR / HEART_VALID_SUBSET /
# HEART_SOURCE_ARGS hooks. Every piece of infrastructure (conda activation,
# resource guard, GPU/disk/fd pre-flight, two-checkpoint workflow, early
# checkpoint, SIGUSR1/SIGTERM handling, cumulative --stop-time-hours,
# provenance, memory monitor, log summary) comes from that launcher and
# heart_lib.sh unchanged.
#
# MATCHED CONFIGURATION ACROSS ARMS
# ---------------------------------
# Both arms are required to share: the H200 General checkpoint, the task,
# architecture, objective and loss weights, the optimizer and polynomial
# schedule, lr 2e-5 / warmup 1000 / weight decay 1e-4, max_steps 200000,
# batch size 448, update_freq 1, n_gpu 1, seed 1, preprocessing, the
# contrastive view policy, the checkpoint schedule and the validation
# subsets. The ONLY intended difference is
# --lnpdb-presentation-fraction (0.00 vs 0.05). cmri_arm_assert_matched()
# writes the matched-configuration fingerprint into the run directory, and
# `--compare` prints the two arms' fingerprints side by side so a reviewer can
# see that nothing else moved.
#
# SAFETY
# ------
#   * check-only by DEFAULT. Nothing is submitted without --submit.
#   * --submit prints the exact sbatch command and requires
#     CMRI_CONFIRM_SUBMIT=1 in the environment as a second, independent
#     confirmation. This library NEVER calls sbatch itself.
#   * run names are fixed per arm and collisions are refused.
#   * outputs go to the isolated CMRI_model roots; the historical
#     runs/h200/{full,continual} and heart_pilot_runs trees are refused.
# =============================================================================

CMRI_OUTPUT_ROOT_DEFAULT=/project/yli4/ypan/runs/h200/CMRI_model
CMRI_RUN_SUBDIR_DEFAULT=arms
CMRI_TASK=unimol_contrastive_lipid_sources
CMRI_EVAL_ROOT_DEFAULT=/project/yli4/ypan/heart_evaluation/CMRI_model

cmri_die()  { echo "ERROR: $*" >&2; exit 1; }
cmri_log()  { echo "[heart $(date '+%F %T')] $*"; }
cmri_warn() { echo "[heart $(date '+%F %T')] WARNING: $*" >&2; }

# Shared GPU node resolver (default cmri-gpu05, overridable). Defined after
# cmri_die/cmri_log so the resolver uses these richer versions.
# shellcheck source=heart_gpu_node.sh
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/heart_gpu_node.sh"

cmri_arm_usage() {
    cat <<EOF
Usage: bash $(basename "${CMRI_ARM_SCRIPT:-$0}") [--check | --submit] [options]

  --check            (DEFAULT) render and validate everything, run the
                     read-only pre-flights, print the exact sbatch command,
                     and exit without submitting anything.
  --submit           print the sbatch command and submit it. Requires
                     CMRI_CONFIRM_SUBMIT=1 in the environment as well.
  --smoke N          short isolated smoke run of N updates into a run
                     directory whose name contains "smoke". Production run
                     directories are never reused for a smoke run.
  --compare          print this arm's matched-configuration fingerprint and
                     the other arm's, if the other arm has one, then exit.
  --dry-run          HEART_DRY_RUN=1 login-node pre-flight (no GPU, no writes).
  --help             this message.

Required environment:
  CMRI_GENERAL_CHECKPOINT   completed H200 General checkpoint (read-only)
                            default $CMRI_GENERAL_CHECKPOINT_DEFAULT
  CMRI_UGI_SPLITS           virtual Ugi lmdb splits.json
                            default $CMRI_UGI_SPLITS_DEFAULT
  CMRI_UGI_MOLECULAR_SPLIT frozen shared Ugi molecular split v2 JSON
  CMRI_LNPDB_SPLITS         LNPDB lmdb splits.json  (ARM B ONLY, required)
Optional environment:
  CMRI_OUTPUT_ROOT          default $CMRI_OUTPUT_ROOT_DEFAULT
  CMRI_MAX_STEPS            default 200000     CMRI_BATCH_SIZE   default 448
  CMRI_VALID_SUBSET         default valid,valid_general (+ valid_lnpdb for arm B)
  CMRI_VIRTUAL_EPOCH_GROUPS default 5000
  CMRI_EXTRA_TASK_ARGS      additional task arguments (no spaces in values)
  CMRI_GPU_NODELIST         pin the job to specific node(s), e.g. cmri-gpu07.
                            Takes precedence over the default. Use
                            auto|any|scheduler|none to hand the choice back to
                            the scheduler.
  CMRI_GPU_EXCLUDE          avoid specific node(s), e.g. cmri-gpu04. Takes
                            precedence over the default, which is then NOT
                            applied (pinning and excluding at once is how an
                            unsatisfiable request gets built).
  CMRI_GPU_DEFAULT_NODE     default cmri-gpu05 -- the node where the H200 CUDA
                            diagnostic passed (it failed on cmri-gpu04). Set
                            empty to let the scheduler choose. Recheck node
                            health on HPC before submitting; the historical
                            diagnostic does not establish present health.
                            Setting NODELIST and EXCLUDE together is refused.
EOF
}

CMRI_GENERAL_CHECKPOINT_DEFAULT=/project/yli4/ypan/runs/h200/full/heart-h200-b448-v1/checkpoint_best.pt
CMRI_UGI_SPLITS_DEFAULT=/project/yli4/ypan/lipid_library/lmdb/splits.json

# $@ = the arm script's command line
cmri_arm_parse() {
    CMRI_MODE=check
    CMRI_SMOKE_UPDATES=""
    CMRI_COMPARE=0
    CMRI_DRY_RUN="${HEART_DRY_RUN:-0}"
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --check)   CMRI_MODE=check ;;
            --submit)  CMRI_MODE=submit ;;
            --compare) CMRI_COMPARE=1 ;;
            --dry-run) CMRI_DRY_RUN=1 ;;
            --smoke)   shift; CMRI_SMOKE_UPDATES="${1:-}"
                       case "$CMRI_SMOKE_UPDATES" in ''|*[!0-9]*|0)
                           cmri_die "--smoke needs a positive integer" ;; esac ;;
            --help|-h) cmri_arm_usage; exit 0 ;;
            *)         cmri_arm_usage >&2; cmri_die "unknown argument: $1" ;;
        esac
        shift
    done
}

cmri_arm_resolve() {
    [ -n "${CMRI_ARM:-}" ]      || cmri_die "CMRI_ARM is not set (arm script bug)"
    [ -n "${CMRI_RUN_NAME:-}" ] || cmri_die "CMRI_RUN_NAME is not set (arm script bug)"
    [ -n "${CMRI_LNPDB_FRACTION:-}" ] || cmri_die "CMRI_LNPDB_FRACTION is not set (arm script bug)"
    # LUMI-lab reference DATA WEIGHTS (not batch percentages). Configurable so a
    # future virtual library or a documented sensitivity study can change them;
    # the reference values are the defaults and both arms must use the same ones.
    CMRI_GENERAL_REFERENCE_WEIGHT="${CMRI_GENERAL_REFERENCE_WEIGHT:-0.5}"
    CMRI_VIRTUAL_REFERENCE_WEIGHT="${CMRI_VIRTUAL_REFERENCE_WEIGHT:-1.0}"

    CMRI_REPO="$(cd "$(dirname "${CMRI_ARM_SCRIPT}")/../../.." && pwd)"
    [ -d "$CMRI_REPO/model/unimol" ] || cmri_die "cannot locate the source checkout from ${CMRI_ARM_SCRIPT}"
    local active_repo=/home/ypan/heart_liver/model_train/heart-molecular-pretraining
    [ "$(cd "$CMRI_REPO" && pwd -P)" = "$(cd "$active_repo" && pwd -P)" ] \
        || cmri_die "use the active HEART source checkout at $active_repo"
    CMRI_LAUNCHER="$CMRI_REPO/model/pretrain/scripts/continual_pretrain_heart-h200.sh"
    [ -f "$CMRI_LAUNCHER" ] || cmri_die "missing launcher: $CMRI_LAUNCHER"

    CMRI_GENERAL_CHECKPOINT="${CMRI_GENERAL_CHECKPOINT:-$CMRI_GENERAL_CHECKPOINT_DEFAULT}"
    CMRI_UGI_SPLITS="${CMRI_UGI_SPLITS:-$CMRI_UGI_SPLITS_DEFAULT}"
    CMRI_UGI_MOLECULAR_SPLIT="${CMRI_UGI_MOLECULAR_SPLIT:-/project/yli4/ypan/lipid_library/ugi_molecular_split_v2/molecular_split.json}"
    [ -r "$CMRI_UGI_MOLECULAR_SPLIT" ] || cmri_die "Create v2 molecular split first: $CMRI_UGI_MOLECULAR_SPLIT"
    CMRI_UGI_3D_VIEW="${CMRI_UGI_3D_VIEW:-/project/yli4/ypan/audits/ugi_3d_final_view/final_dataset_view.json}"
    [ -r "$CMRI_UGI_3D_VIEW" ] || cmri_die "Missing Ugi 3D view: $CMRI_UGI_3D_VIEW"
    CMRI_OUTPUT_ROOT="${CMRI_OUTPUT_ROOT:-$CMRI_OUTPUT_ROOT_DEFAULT}"
    # The General training set the replay fraction is derived from, and the one
    # the engine trains on. Same value, same variable name as the engine, so a
    # replay fraction can never be derived from a different dataset than the
    # one that is replayed.
    CMRI_DATA_PATH="${CMRI_DATA_PATH:-${HEART_DATA_PATH:-/project/yli4/ypan/UniMolReference/ligand_data/ligands}}"
    CMRI_RUN_SUBDIR="${CMRI_RUN_SUBDIR:-$CMRI_RUN_SUBDIR_DEFAULT}"
    CMRI_MAX_STEPS="${CMRI_MAX_STEPS:-200000}"
    CMRI_BATCH_SIZE="${CMRI_BATCH_SIZE:-448}"
    CMRI_UPDATE_FREQ="${CMRI_UPDATE_FREQ:-1}"
    CMRI_N_GPU="${CMRI_N_GPU:-1}"
    CMRI_VIRTUAL_EPOCH_GROUPS="${CMRI_VIRTUAL_EPOCH_GROUPS:-5000}"
    CMRI_EVAL_ROOT="${CMRI_EVAL_ROOT:-$CMRI_EVAL_ROOT_DEFAULT}"

    for v in CMRI_MAX_STEPS CMRI_BATCH_SIZE CMRI_UPDATE_FREQ CMRI_N_GPU CMRI_VIRTUAL_EPOCH_GROUPS; do
        case "${!v}" in ''|*[!0-9]*) cmri_die "$v must be a positive integer (got '${!v}')" ;; esac
        [ "${!v}" -ge 1 ] || cmri_die "$v must be >= 1 (got ${!v})"
    done
    [ "$CMRI_BATCH_SIZE" -ge 2 ] || cmri_die "CMRI_BATCH_SIZE is the contrastive group size; it must be >= 2"
    if [ "$CMRI_UPDATE_FREQ" -gt 1 ]; then
        cmri_warn "UPDATE_FREQ=$CMRI_UPDATE_FREQ: gradient accumulation reproduces the effective batch for the reconstruction losses but NOT the contrastive negative pool. The effective contrastive group stays $CMRI_BATCH_SIZE. Report memory evidence and agree a matched setting for BOTH arms before using this."
    fi
    if [ "$CMRI_BATCH_SIZE" != "448" ]; then
        cmri_warn "BATCH_SIZE=$CMRI_BATCH_SIZE is not the historical 448: the contrastive negative pool changes ($((2 * CMRI_BATCH_SIZE - 2)) negatives per anchor instead of 894). Both arms MUST use the same value and the change must be recorded as a scientific decision."
    fi

    # --- required inputs
    [ -f "$CMRI_GENERAL_CHECKPOINT" ] || cmri_die "CMRI_GENERAL_CHECKPOINT not found: $CMRI_GENERAL_CHECKPOINT"
    [ -r "$CMRI_GENERAL_CHECKPOINT" ] || cmri_die "CMRI_GENERAL_CHECKPOINT not readable: $CMRI_GENERAL_CHECKPOINT"
    [ -w "$CMRI_GENERAL_CHECKPOINT" ] && cmri_warn "the General checkpoint is writable by this user; it must be treated as read-only"
    [ -f "$CMRI_UGI_SPLITS" ] || cmri_die "CMRI_UGI_SPLITS not found: $CMRI_UGI_SPLITS"

    # --- General replay: DERIVED from the LUMI-lab reference data weights and
    #     the measured training-eligible record counts. Never hardcoded, never
    #     defaulted. Both arms derive it from the SAME counts, so their General
    #     exposure matches by construction.
    cmri_derive_general_replay
    CMRI_FRACTION_VIRTUAL="$(awk -v l="$CMRI_LNPDB_FRACTION" -v g="$CMRI_GENERAL_FRACTION" 'BEGIN{printf "%.12f", 1-l-g}')"
    awk -v v="$CMRI_FRACTION_VIRTUAL" 'BEGIN{exit !(v > 0)}' \
        || cmri_die "General replay $CMRI_GENERAL_FRACTION + LNPDB $CMRI_LNPDB_FRACTION leaves $CMRI_FRACTION_VIRTUAL for the virtual Ugi library. Report this; do not reduce the LNPDB fraction to compensate."
    if [ "$CMRI_LNPDB_FRACTION" != "0" ] && [ "$CMRI_LNPDB_FRACTION" != "0.0" ]; then
        [ -n "${CMRI_LNPDB_SPLITS:-}" ] \
            || cmri_die "arm $CMRI_ARM needs CMRI_LNPDB_SPLITS=<lnpdb lmdb dir>/splits.json. The 5% ratio is NEVER adjusted automatically when LNPDB data is missing or fails QC: report the blocker and request scientific review."
        [ -f "$CMRI_LNPDB_SPLITS" ] || cmri_die "CMRI_LNPDB_SPLITS not found: $CMRI_LNPDB_SPLITS"
    elif [ -n "${CMRI_LNPDB_SPLITS:-}" ]; then
        cmri_die "arm $CMRI_ARM is the virtual-library-only arm; refusing to accept CMRI_LNPDB_SPLITS so LNPDB cannot leak into it"
    fi

    # --- run name / output isolation
    if [ -n "$CMRI_SMOKE_UPDATES" ]; then
        CMRI_RUN_NAME="${CMRI_RUN_NAME}-smoke"
    else
        case "$CMRI_RUN_NAME" in *smoke*) cmri_die "a production run name must not contain 'smoke'" ;; esac
    fi
    CMRI_SAVE_DIR="$CMRI_OUTPUT_ROOT/$CMRI_RUN_SUBDIR/$CMRI_RUN_NAME"
    case "$CMRI_SAVE_DIR" in
        */runs/h200/full/*|*/runs/h200/continual/*|*heart_pilot_runs*)
            cmri_die "refusing to write into a historical run tree: $CMRI_SAVE_DIR" ;;
    esac
    if [ -e "$CMRI_SAVE_DIR" ] && [ ! -f "$CMRI_SAVE_DIR/checkpoint_last.pt" ] \
            && [ -n "$(ls -A "$CMRI_SAVE_DIR" 2>/dev/null)" ]; then
        cmri_warn "$CMRI_SAVE_DIR already exists without checkpoint_last.pt; inspect it before submitting (a resume needs checkpoint_last.pt, a new run needs an empty directory)"
    fi

    # --- validation subsets: identical in both arms except valid_lnpdb,
    #     which only exists when an LNPDB held-out split is configured.
    if [ -n "${CMRI_VALID_SUBSET:-}" ]; then
        CMRI_VALID="$CMRI_VALID_SUBSET"
    elif [ -n "${CMRI_LNPDB_SPLITS:-}" ]; then
        CMRI_VALID="valid,valid_general,valid_lnpdb"
    else
        CMRI_VALID="valid,valid_general"
    fi

    # --- task arguments for the source-weighted task
    # The task re-derives the fraction from the same counts rather than being
    # handed a number, so the value that trains cannot drift from the value the
    # fingerprint records. --general-presentation-fraction is NOT passed: in
    # reference-weights mode it is ignored, and passing it would suggest the
    # replay share is a free parameter.
    CMRI_TASK_ARGS=(
        --lipid-splits "$CMRI_UGI_SPLITS"
        --ugi-molecular-split "$CMRI_UGI_MOLECULAR_SPLIT"
        --ugi-molecular-split-sha256 "$CMRI_UGI_MOLECULAR_SHA"
        --lnpdb-presentation-fraction "$CMRI_LNPDB_FRACTION"
        --general-replay-mode reference-weights
        --general-reference-weight "$CMRI_GENERAL_REFERENCE_WEIGHT"
        --virtual-reference-weight "$CMRI_VIRTUAL_REFERENCE_WEIGHT"
        --source-virtual-epoch-groups "$CMRI_VIRTUAL_EPOCH_GROUPS"
        --source-mixture-report "$CMRI_SAVE_DIR/source_mixture_report.json"
        # The source-fraction contract (tolerance 1e-6) is defined over the
        # PRODUCTION budget. A smoke run and segment 1 of the early-checkpoint
        # workflow stop earlier (--max-update N); they execute a prefix of the
        # same deterministic schedule, which the task verifies is exactly the
        # integer schedule. Without this the 1e-6 check would be evaluated
        # over N*448 presentations, where rounding alone can exceed it.
        --source-schedule-horizon-updates "$CMRI_MAX_STEPS"
        --require-source-fraction-tolerance 1e-6
    )
    [ -n "${CMRI_LNPDB_SPLITS:-}" ] && CMRI_TASK_ARGS+=(--lnpdb-splits "$CMRI_LNPDB_SPLITS")
    [ -n "${CMRI_UGI_3D_VIEW:-}" ]  && CMRI_TASK_ARGS+=(--lipid-3d-view "$CMRI_UGI_3D_VIEW")
    [ -n "${CMRI_LNPDB_3D_VIEW:-}" ] && CMRI_TASK_ARGS+=(--lnpdb-3d-view "$CMRI_LNPDB_3D_VIEW")
    if [ -n "${CMRI_EXTRA_TASK_ARGS:-}" ]; then
        case " $CMRI_EXTRA_TASK_ARGS " in
            *" --ugi-molecular-split"*|*" --lipid-splits"*|*" --virtual-record-count"*|*" --general-record-count"*)
                cmri_die "do not override v2 split or measured counts through CMRI_EXTRA_TASK_ARGS" ;;
        esac
        # shellcheck disable=SC2206
        CMRI_TASK_ARGS+=(${CMRI_EXTRA_TASK_ARGS})
    fi
    for a in "${CMRI_TASK_ARGS[@]}"; do
        case "$a" in
            *" "*) cmri_die "task argument %r contains a space; HEART_SOURCE_ARGS is word-split, so paths must not contain spaces: $a" ;;
        esac
    done
}

cmri_arm_fingerprint() {
    # One line per matched setting; a reviewer diffs the two arms' files.
    # Resolve the node first so the fingerprint records what will actually be
    # requested. With the shared default both arms fingerprint identically.
    cmri_resolve_gpu_node
    cat <<EOF
arm                        $CMRI_ARM
model_display_name         $CMRI_MODEL_NAME
run_name                   $CMRI_RUN_NAME
task                       $CMRI_TASK
loss                       unimol_contrastive
arch                       unimol_contrastive_base
general_checkpoint         $CMRI_GENERAL_CHECKPOINT
general_checkpoint_sha256  ${CMRI_CKPT_SHA:-<not computed in this mode>}
general_replay_fraction    $CMRI_GENERAL_FRACTION
general_replay_derivation  reference-weights (LUMI-lab data weights, applied once)
general_reference_weight   $CMRI_GENERAL_REFERENCE_WEIGHT
virtual_reference_weight   $CMRI_VIRTUAL_REFERENCE_WEIGHT
general_records_counted    ${CMRI_GENERAL_RECORDS_SEEN:-<unknown>}
virtual_records_counted    ${CMRI_VIRTUAL_RECORDS_SEEN:-<unknown>}
general_selected_records   ${CMRI_GENERAL_SELECTED:-<unknown>}
general_count_provenance   $CMRI_REPLAY_SOURCE
general_data_path          $CMRI_DATA_PATH
virtual_ugi_fraction       $CMRI_FRACTION_VIRTUAL
lnpdb_fraction             $CMRI_LNPDB_FRACTION
ugi_splits                 $CMRI_UGI_SPLITS
ugi_splits_sha256          ${CMRI_UGI_SHA:-<not computed in this mode>}
ugi_molecular_split        $CMRI_UGI_MOLECULAR_SPLIT
ugi_molecular_split_sha256 $CMRI_UGI_MOLECULAR_SHA
lnpdb_splits               ${CMRI_LNPDB_SPLITS:-<none>}
lnpdb_splits_sha256        ${CMRI_LNPDB_SHA:-<none>}
max_steps                  $CMRI_MAX_STEPS
batch_size_group_size      $CMRI_BATCH_SIZE
update_freq                $CMRI_UPDATE_FREQ
n_gpu                      $CMRI_N_GPU
lr                         2e-5
warmup_updates             1000
weight_decay               1e-4
seed                       1
contrastive_loss_weight    10.0
masked_token_loss          0.5
masked_coord_loss          1
masked_dist_loss           5
contrastive_view_mode      independent
valid_subsets              $CMRI_VALID
save_interval_updates      1000
validate_interval_updates  1000
virtual_epoch_groups       $CMRI_VIRTUAL_EPOCH_GROUPS
source_schedule_horizon    $CMRI_MAX_STEPS
source_fraction_tolerance  1e-6
output_root                $CMRI_OUTPUT_ROOT
save_dir                   $CMRI_SAVE_DIR
gpu_nodelist               ${CMRI_GPU_NODELIST:-<unset: default applies>}
gpu_exclude                ${CMRI_GPU_EXCLUDE:-<none>}
gpu_node_default           ${CMRI_GPU_DEFAULT_NODE:-<none>}
gpu_node_resolved          ${CMRI_GPU_NODE_SOURCE:-<unresolved>}
EOF
}

cmri_arm_hashes() {
    local py="${CMRI_PYTHON:-python}"
    CMRI_CKPT_SHA="$("$py" - "$CMRI_GENERAL_CHECKPOINT" <<'PY' 2>/dev/null || echo "<unavailable>"
import hashlib, sys
h = hashlib.sha256()
with open(sys.argv[1], "rb") as fh:
    for b in iter(lambda: fh.read(4 << 20), b""):
        h.update(b)
print(h.hexdigest())
PY
)"
    CMRI_UGI_SHA="$("$py" -c 'import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$CMRI_UGI_SPLITS" 2>/dev/null || echo "<unavailable>")"
    if [ -n "${CMRI_LNPDB_SPLITS:-}" ]; then
        CMRI_LNPDB_SHA="$("$py" -c 'import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$CMRI_LNPDB_SPLITS" 2>/dev/null || echo "<unavailable>")"
    fi
}

cmri_arm_compare() {
    local other_a="$CMRI_OUTPUT_ROOT/$CMRI_RUN_SUBDIR/CMRI_model-continual-ugi-v2/matched_configuration.txt"
    local other_b="$CMRI_OUTPUT_ROOT/$CMRI_RUN_SUBDIR/CMRI_model-continual-ugi-lnpdb-v2/matched_configuration.txt"
    echo "=== this arm ($CMRI_ARM) ==="
    cmri_arm_fingerprint
    for f in "$other_a" "$other_b"; do
        case "$f" in */"$CMRI_RUN_NAME"/*) continue ;; esac
        if [ -f "$f" ]; then
            echo
            echo "=== recorded fingerprint: $f ==="
            cat "$f"
            echo
            echo "=== differences (expected: arm, model_display_name, run_name, lnpdb_*, virtual_ugi_fraction, save_dir) ==="
            diff <(cmri_arm_fingerprint) "$f" || true
            # General exposure MUST match: it is the shared baseline the
            # LNPDB intervention is measured against. A difference here is not
            # an "expected" difference, it invalidates the comparison.
            other_g="$(sed -n 's/^general_replay_fraction  *//p' "$f" | head -1)"
            if [ -n "$other_g" ] && [ "$other_g" != "$CMRI_GENERAL_FRACTION" ]; then
                cmri_warn "GENERAL REPLAY MISMATCH: this arm derives $CMRI_GENERAL_FRACTION, $f recorded $other_g. The arms would see different amounts of General data, so the comparison is not matched. Re-derive both arms from the SAME record counts before submitting."
            elif [ -n "$other_g" ]; then
                echo "general replay matches both arms: $CMRI_GENERAL_FRACTION"
            fi
            other_c="$(sed -n 's/^general_records_counted  *//p' "$f" | head -1)"
            if [ -n "$other_c" ] && [ "$other_c" != "${CMRI_GENERAL_RECORDS_SEEN:-}" ]; then
                cmri_warn "the two arms derived the replay fraction from DIFFERENT general record counts (${CMRI_GENERAL_RECORDS_SEEN:-?} vs $other_c); the fractions can only agree by coincidence"
            fi
        else
            echo
            echo "(no recorded fingerprint at $f yet)"
        fi
    done
}

cmri_arm_print_plan() {
    local presentations=$(( CMRI_MAX_STEPS * CMRI_BATCH_SIZE * CMRI_UPDATE_FREQ ))
    cat <<EOF

================================================================================
 HEART continual pretraining — ARM $CMRI_ARM : $CMRI_MODEL_NAME
================================================================================
 run name             $CMRI_RUN_NAME
 run directory        $CMRI_SAVE_DIR
 initialised from     $CMRI_GENERAL_CHECKPOINT   (read-only, never modified)
 task                 $CMRI_TASK
 general replay       $(awk -v f="$CMRI_GENERAL_FRACTION" 'BEGIN{printf "%.4f%%", 100*f}') of ALL presentations, DERIVED from the
                      LUMI-lab reference data weights (general $CMRI_GENERAL_REFERENCE_WEIGHT, virtual
                      $CMRI_VIRTUAL_REFERENCE_WEIGHT) and the measured record counts
                      (general ${CMRI_GENERAL_RECORDS_SEEN:-?}, virtual ${CMRI_VIRTUAL_RECORDS_SEEN:-?}).
                      Provenance: $CMRI_REPLAY_SOURCE
                      IDENTICAL in both arms: LNPDB replaces VIRTUAL presentations only.
 source mixture       general $(awk -v f="$CMRI_GENERAL_FRACTION" 'BEGIN{printf "%.2f%%", 100*f}')  |  virtual Ugi $(awk -v f="$CMRI_FRACTION_VIRTUAL" 'BEGIN{printf "%.2f%%", 100*f}')  |  LNPDB $(awk -v f="$CMRI_LNPDB_FRACTION" 'BEGIN{printf "%.2f%%", 100*f}')
                      (MOLECULE PRESENTATION fractions per contrastive group,
                       NOT LUMI per-epoch data weights)
 budget               $CMRI_MAX_STEPS updates x $CMRI_BATCH_SIZE molecules x update-freq $CMRI_UPDATE_FREQ
                      = $presentations molecule presentations
 LNPDB presentations  $(awk -v p="$presentations" -v f="$CMRI_LNPDB_FRACTION" 'BEGIN{printf "%d", p*f}')  (~$(awk -v b="$CMRI_BATCH_SIZE" -v f="$CMRI_LNPDB_FRACTION" 'BEGIN{printf "%.1f", b*f}') per group of $CMRI_BATCH_SIZE)
 contrastive pool     $((2 * CMRI_BATCH_SIZE - 2)) negatives per anchor (group size $CMRI_BATCH_SIZE, 2 views)
 validation subsets   $CMRI_VALID
 fixed budget         LNPDB REPLACES virtual Ugi presentations; arm B does not
                      train longer than arm A
================================================================================
EOF
}

# ---------------------------------------------------------------- v2 guard
# The engine runs `python -m heart_v2.guard --profile continual` at job start.
# That guard REFUSES a job which carries no HEART_V2_PROFILE unless
# HEART_V2_ALLOW_DIRECT=1, so an arm submitted straight through sbatch would
# have died on arrival with exit 1 after the allocation was granted.
#
# WHY NOT `bin/heart continual --submit`
#
#   That is the validated profile submission path and it would be the first
#   choice, but it is not parameterisable for two arms: it derives the run name
#   and output root from config/heart_v2.yaml, applies _fixed_checks() tying
#   continual.* to the LUMI hard-codes, submits the ENGINE rather than the arm
#   wrapper, and passes none of the arm env (task, source fractions, LNPDB
#   splits). Routing the arms through it would mean either editing the frozen
#   config per arm or abandoning the matched-configuration fingerprint.
#
# WHAT WE DO INSTEAD: reuse the profile MECHANISM rather than its submitter.
# We export HEART_V2_PROFILE=continual and HEART_V2_CONFIG_SHA=<hash now>,
# which is exactly what bin/heart exports. Consequences, all deliberate:
#
#   * every allocation check still runs (CPUs, memory, partition, GPU count,
#     GPU type, node pin) -- check_allocation() is reached either way;
#   * the configuration-DRIFT check also runs, which HEART_V2_ALLOW_DIRECT=1
#     would have skipped. Editing config/heart_v2.yaml between submission and
#     job start now fails the job closed, as it does for bin/heart;
#   * profile identity is enforced: the guard refuses if the engine's
#     --profile disagrees with what we declare here.
#
# So this is STRICTLY STRONGER than the direct-submission escape, and nothing
# in the guard is removed, weakened or bypassed. The wrapper's #SBATCH header
# is the `continual` profile verbatim (16 CPUs, 200G, gpu:h200:1, partition
# gpu, 2-00:00:00, B:USR1@1800), which is what the allocation is checked
# against; test_v2_slurm_config.py keeps the header and the profile in step.
#
# Fails CLOSED: if the hash cannot be computed we refuse to submit rather than
# fall back to HEART_V2_ALLOW_DIRECT=1.
cmri_v2_config_sha() {
    local py="${CMRI_PYTHON:-python}" sha
    sha="$(cd "$CMRI_REPO/model/pretrain" && "$py" -c 'from heart_v2 import config as C; cfg, path, _ = C.load(); print(C.config_hash(cfg))' 2>/dev/null | tr -d "\r\n")"
    case "$sha" in
        [0-9a-f][0-9a-f][0-9a-f][0-9a-f]*) printf '%s' "$sha" ;;
        *) return 1 ;;
    esac
}

# --------------------------------------------------------- General replay
# LUMI-lab's reference data weights (General 0.5, Virtual 1.0) are per-source
# DATASET SAMPLING FRACTIONS, not batch percentages. The replay share of the
# presentation stream follows from the counts they select:
#
#   p_general = floor(0.5*N_general) / (floor(0.5*N_general) + floor(1.0*N_virtual))
#
# With the historical counts that is ~38.33%, but the value USED is always the
# one derived from the datasets on disk. The weights are applied exactly once,
# here; the legacy --general-data-weight / --lipid-data-weight path is not used
# as well, which would apply them twice.
#
# Fails closed. v2 requires measured counts; no explicit count overrides.
cmri_derive_general_replay() {
    local py="${CMRI_PYTHON:-python}" tool args out
    tool="$CMRI_REPO/model/pretrain/tools/check_source_sampler.py"
    [ -f "$tool" ] || cmri_die "missing $tool (needed to derive the General replay fraction)"

    CMRI_REPLAY_SOURCE="measured from the training LMDBs and v2 molecular index"
    args=(--derive-replay
          --group-size "$CMRI_BATCH_SIZE" --updates "$CMRI_MAX_STEPS"
          --update-freq "$CMRI_UPDATE_FREQ" --lnpdb-fraction "$CMRI_LNPDB_FRACTION"
          --general-reference-weight "$CMRI_GENERAL_REFERENCE_WEIGHT"
          --virtual-reference-weight "$CMRI_VIRTUAL_REFERENCE_WEIGHT")
    if [ -n "${CMRI_GENERAL_RECORDS:-}" ] || [ -n "${CMRI_VIRTUAL_RECORDS:-}" ]; then
        cmri_die "v2 requires measured record counts; unset CMRI_GENERAL_RECORDS and CMRI_VIRTUAL_RECORDS"
    fi
    args+=(--general-data "$CMRI_DATA_PATH" --lipid-splits "$CMRI_UGI_SPLITS"
           --ugi-molecular-split "$CMRI_UGI_MOLECULAR_SPLIT")
    [ -n "${CMRI_REPLAY_RECEIPT:-}" ] && args+=(--json-out "$CMRI_REPLAY_RECEIPT")

    out="$("$py" "$tool" "${args[@]}" 2>&1)" || {
        printf '%s\n' "$out" >&2
        cmri_die "could not derive the General replay fraction. It is never defaulted: a wrong replay fraction silently changes the experiment. Verify the general train.lmdb and the virtual Ugi manifests, then re-run."
    }
    CMRI_UGI_MOLECULAR_SHA="$(printf '%s\n' "$out" | sed -n 's/^ ugi molecular split sha256 \([0-9a-f]*\)$/\1/p' | head -1)"
    [ "${#CMRI_UGI_MOLECULAR_SHA}" = 64 ] || cmri_die "could not obtain molecular split digest"
    CMRI_GENERAL_FRACTION="$(printf '%s\n' "$out" | sed -n 's/^ p_general = \([0-9.]*\) .*/\1/p' | head -1)"
    CMRI_GENERAL_RECORDS_SEEN="$(printf '%s\n' "$out" | sed -n 's/^ general records (training-eligible) *\([0-9]*\)$/\1/p' | head -1)"
    CMRI_VIRTUAL_RECORDS_SEEN="$(printf '%s\n' "$out" | sed -n 's/^ virtual Ugi records *\([0-9]*\)$/\1/p' | head -1)"
    CMRI_GENERAL_SELECTED="$(printf '%s\n' "$out" | sed -n 's/^ selected by the weights *general \([0-9]*\) .*/\1/p' | head -1)"
    case "$CMRI_GENERAL_FRACTION" in
        0.[0-9]*) ;;
        *) printf '%s\n' "$out" >&2
           cmri_die "could not parse the derived General replay fraction from the preflight output" ;;
    esac
    CMRI_REPLAY_PLAN="$out"
    cmri_log "General replay derived: $CMRI_GENERAL_FRACTION ($CMRI_REPLAY_SOURCE)"
}

# Builds CMRI_ENV (the env assignments) and CMRI_SBATCH (the command).
cmri_arm_build_command() {
    local v2_sha=""
    if ! v2_sha="$(cmri_v2_config_sha)"; then
        cmri_die "cannot compute the heart_v2 configuration hash (needed by the resource guard).
       Run from a checkout whose model/pretrain/heart_v2/ is importable, with
       CMRI_PYTHON pointing at the heart_gpu interpreter if 'python' is not it.
       Refusing to submit without the profile contract: the engine's guard
       would reject the job on arrival."
    fi
    CMRI_ENV=(
        "HEART_REPO=$CMRI_REPO"
        "HEART_DATA_PATH=$CMRI_DATA_PATH"
        "HEART_V2_PROFILE=continual"
        "HEART_V2_CONFIG_SHA=$v2_sha"
        "HEART_CONFIRM_CONTINUAL=1"
        "HEART_CONTINUAL_TASK=$CMRI_TASK"
        "HEART_RUN_SUBDIR=$CMRI_RUN_SUBDIR"
        "HEART_VALID_SUBSET=$CMRI_VALID"
        "HEART_OUTPUT_ROOT=$CMRI_OUTPUT_ROOT"
        "HEART_GENERAL_CHECKPOINT=$CMRI_GENERAL_CHECKPOINT"
        "HEART_LIPID_SPLITS=$CMRI_UGI_SPLITS"
        "HEART_SOURCE_ARGS=${CMRI_TASK_ARGS[*]}"
        "RUN_NAME=$CMRI_RUN_NAME"
        "BATCH_SIZE=$CMRI_BATCH_SIZE"
        "UPDATE_FREQ=$CMRI_UPDATE_FREQ"
        "N_GPU=$CMRI_N_GPU"
        "MAX_STEPS=$CMRI_MAX_STEPS"
    )
    [ -n "$CMRI_SMOKE_UPDATES" ] && CMRI_ENV+=("HEART_CONTINUAL_SMOKE_UPDATES=$CMRI_SMOKE_UPDATES")
    if [ -n "${CMRI_EXTRA_ENV:-}" ]; then
        local override
        for override in ${CMRI_EXTRA_ENV}; do
            case "$override" in HEART_SOURCE_ARGS=*|HEART_LIPID_SPLITS=*|HEART_CONTINUAL_TASK=*|RUN_NAME=*|HEART_EXTRA_ARGS=*)
                cmri_die "refusing v2-sensitive CMRI_EXTRA_ENV override: ${override%%=*}" ;; esac
        done
        CMRI_ENV+=(${CMRI_EXTRA_ENV})
    fi
    # Node selection: CONFIGURABLE, defaulting to cmri-gpu05 because the H200
    # CUDA diagnostic passed there and failed on cmri-gpu04. An explicit
    # CMRI_GPU_NODELIST or CMRI_GPU_EXCLUDE takes precedence over the default,
    # setting both is refused, and the resolver never emits two contradictory
    # node constraints. See scripts/heart_gpu_node.sh.
    cmri_resolve_gpu_node
    CMRI_SBATCH=(sbatch --export=ALL "--job-name=$CMRI_RUN_NAME" "--output=$CMRI_OUTPUT_ROOT/slurm/%x-%j.out" "--error=$CMRI_OUTPUT_ROOT/slurm/%x-%j.err")
    if [ "${#CMRI_GPU_NODE_FLAGS[@]}" -gt 0 ]; then
        CMRI_SBATCH+=("${CMRI_GPU_NODE_FLAGS[@]}")
    fi
    cmri_log "GPU node selection: $CMRI_GPU_NODE_SOURCE"
    CMRI_SBATCH+=("$CMRI_LAUNCHER")
}

# Shell-quote one value for a copy-pasteable command line.
cmri_shell_quote() {
    printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"
}

cmri_arm_print_command() {
    # Single-quoted, paste-safe assignments. printf %q escapes commas and
    # slashes, which is valid shell but unreadable in a command a human has to
    # review before submitting a two-day GPU job.
    echo
    echo "--- exact submission command (run from $CMRI_REPO/model/pretrain) ---"
    echo "mkdir -p $CMRI_OUTPUT_ROOT/slurm"
    local kv name value
    for kv in "${CMRI_ENV[@]}"; do
        name="${kv%%=*}"
        value="${kv#*=}"
        printf '%s=%s \\\n' "$name" "$(cmri_shell_quote "$value")"
    done
    # Print the ACTUAL command array, so what a reviewer reads cannot drift
    # from what --submit would run (node selection, for instance).
    local part
    for part in "${CMRI_SBATCH[@]}"; do
        case "$part" in
            sbatch) printf 'sbatch' ;;
            *)      printf ' %s' "$(cmri_shell_quote "$part")" ;;
        esac
    done
    printf '\n'
    echo
    echo "--- login-node pre-flight only (no GPU, writes nothing) ---"
    for kv in "${CMRI_ENV[@]}"; do
        name="${kv%%=*}"
        value="${kv#*=}"
        printf '%s=%s \\\n' "$name" "$(cmri_shell_quote "$value")"
    done
    printf 'HEART_DRY_RUN=1 bash %s\n' "$(cmri_shell_quote "$CMRI_LAUNCHER")"
    echo
}

# Read-only pre-flights. Everything here either reads or computes; nothing is
# written outside an explicit --submit.
cmri_arm_preflight() {
    local py="${CMRI_PYTHON:-python}"
    local tools="$CMRI_REPO/model/pretrain/tools"
    echo "--- pre-flight 1/4: source sampler schedule (arithmetic only, no data access) ---"
    "$py" "$tools/check_source_sampler.py" \
        --group-size "$CMRI_BATCH_SIZE" \
        --updates "$CMRI_MAX_STEPS" \
        --update-freq "$CMRI_UPDATE_FREQ" \
        --lnpdb-fraction "$CMRI_LNPDB_FRACTION" \
        --general-fraction "$CMRI_GENERAL_FRACTION" \
        --virtual-epoch-groups "$CMRI_VIRTUAL_EPOCH_GROUPS" \
        --virtual-identities "$CMRI_VIRTUAL_RECORDS_SEEN" \
        ${CMRI_LNPDB_IDENTITIES:+--lnpdb-identities "$CMRI_LNPDB_IDENTITIES"} \
        --plan-only \
        || cmri_die "the source sampler schedule cannot honour this configuration"

    echo "--- pre-flight 2/4: LNPDB readiness receipts ---"
    if [ -n "${CMRI_LNPDB_SPLITS:-}" ]; then
        "$py" "$tools/check_lnpdb_readiness.py" --splits "$CMRI_LNPDB_SPLITS" \
            ${CMRI_LNPDB_3D_VIEW:+--three-d-view "$CMRI_LNPDB_3D_VIEW"} \
            ${CMRI_LNPDB_HOLDOUT:+--holdout-evidence "$CMRI_LNPDB_HOLDOUT"} \
            || cmri_die "LNPDB readiness check failed: report the blocker and request scientific review; do NOT lower the 5% fraction"
    else
        echo "  arm A: no LNPDB configured (virtual-library-only arm) -- nothing to check"
    fi

    echo "--- pre-flight 3/4: virtual Ugi library + general dictionary (read-only) ---"
    if [ -f "$CMRI_UGI_SPLITS" ]; then
        "$py" "$tools/check_continual_data.py" \
            --general "$CMRI_DATA_PATH" \
            --lipid-splits "$CMRI_UGI_SPLITS" --lipid-3d-view "$CMRI_UGI_3D_VIEW" --sample 16 --lipid-shards 16 \
            || cmri_warn "the existing continual data preflight reported problems; the launcher repeats it and will refuse to start"
    fi

    echo "--- pre-flight 4/4: Uni-Core task registration ---"
    if (cd "$CMRI_REPO/model" && "$py" pretrain/tools/check_continual_registry.py \
            --user-dir ./unimol --task "$CMRI_TASK" \
            --require-option=--ugi-molecular-split \
            --require-option=--ugi-molecular-split-sha256 \
            --require-option=--lnpdb-presentation-fraction \
            --require-option=--general-presentation-fraction \
            --require-option=--source-virtual-epoch-groups \
            --require-option=--source-schedule-horizon-updates >/dev/null 2>&1); then
        echo "  OK: $CMRI_TASK is registered with its options"
    else
        cmri_warn "could not verify the $CMRI_TASK registration here (Uni-Core may not be importable on this host). The launcher repeats this check and refuses to start if it fails."
    fi

    if [ "$CMRI_DRY_RUN" = "1" ]; then
        echo "--- HEART_DRY_RUN=1 login-node pre-flight (no GPU, writes nothing) ---"
        env "${CMRI_ENV[@]}" HEART_DRY_RUN=1 bash "$CMRI_LAUNCHER" \
            || cmri_die "the launcher pre-flight failed"
    fi
}

cmri_arm_finish() {
    if [ "$CMRI_MODE" != "submit" ]; then
        cat <<EOF

================================================================================
 CHECK ONLY — NOTHING WAS SUBMITTED AND NO TRAINING WAS STARTED.
 Review the plan, the matched-configuration fingerprint and the pre-flight
 output above. To submit, re-run with BOTH:
     CMRI_CONFIRM_SUBMIT=1  and  --submit
 Submit arm A and arm B separately; they are independent jobs.
================================================================================
EOF
        return 0
    fi
    [ "${CMRI_CONFIRM_SUBMIT:-0}" = "1" ] \
        || cmri_die "--submit also requires CMRI_CONFIRM_SUBMIT=1 in the environment (two independent confirmations are deliberate)"
    command -v sbatch >/dev/null 2>&1 || cmri_die "sbatch not found: submit from a CMRI login node"
    local recorded other
    if [ -f "$CMRI_SAVE_DIR/checkpoint_last.pt" ] && [ ! -f "$CMRI_SAVE_DIR/matched_configuration.txt" ]; then
        cmri_die "v2 resume has no recorded split fingerprint: $CMRI_SAVE_DIR"
    fi
    for other in "$CMRI_SAVE_DIR/matched_configuration.txt" \
        "$CMRI_OUTPUT_ROOT/$CMRI_RUN_SUBDIR/CMRI_model-continual-ugi-v2/matched_configuration.txt" \
        "$CMRI_OUTPUT_ROOT/$CMRI_RUN_SUBDIR/CMRI_model-continual-ugi-lnpdb-v2/matched_configuration.txt"; do
        [ -f "$other" ] || continue
        recorded="$(sed -n 's/^ugi_molecular_split_sha256  *//p' "$other")"
        [ "$recorded" = "$CMRI_UGI_MOLECULAR_SHA" ] || cmri_die "v2 split mismatch: $other"
    done
    mkdir -p "$CMRI_OUTPUT_ROOT/slurm" "$CMRI_SAVE_DIR"
    cmri_arm_fingerprint > "$CMRI_SAVE_DIR/matched_configuration.txt"
    cmri_log "matched configuration recorded: $CMRI_SAVE_DIR/matched_configuration.txt"
    cmri_log "submitting arm $CMRI_ARM ($CMRI_MODEL_NAME) as $CMRI_RUN_NAME"
    env "${CMRI_ENV[@]}" "${CMRI_SBATCH[@]}"
}
