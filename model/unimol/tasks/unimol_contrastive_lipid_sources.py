# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# CMRI_model continual pretraining task for the two production arms:
#
#   CMRI_model-Ugi        virtual Ugi lipid library + General replay   (arm A)
#   CMRI_model-Ugi-LNPDB   95% virtual Ugi / 5% LNPDB             (arm B)
#
# Both arms initialise from the SAME protected H200 General checkpoint and
# differ only in `--lnpdb-presentation-fraction`.
#
# HOW THIS DIFFERS FROM THE EXISTING TASKS (read before use)
# ----------------------------------------------------------
# `unimol_contrastive_continual` (kept, unchanged) implements LUMI's
# general-replay mixture: its `--general-data-weight` / `--lipid-data-weight`
# are per-epoch subsample FRACTIONS OF EACH DATASET, and the realised
# mini-batch ratio is whatever the sampled counts happen to be. It also
# requires a general LMDB and rejects weight 0, so it cannot express an exact
# per-group share of either source.
#
# `unimol_contrastive_pilot` (kept, unchanged) ran the historical A/B pilots:
# General replay + Ugi versus General replay + Ugi with 5% LNPDB *within the
# lipid stream*, sampling LNPDB WITH replacement. Those pilots are NOT these
# arms and their labels must not be reused.
#
# This task:
#   * derives General replay from the LUMI-lab reference data weights and the
#     measured record counts (`--general-replay-mode reference-weights`), the
#     PRODUCTION setting; `explicit` mode is kept for pilots and local tests,
#     which is the requested virtual-only versus virtual+LNPDB experiment;
#   * expresses the mixture as MOLECULE PRESENTATION FRACTIONS PER CONTRASTIVE
#     GROUP, enforced by an integer deterministic schedule
#     (see unimol/data/source_weighted_dataset.py);
#   * never duplicates a record physically and never repeats a molecule inside
#     one contrastive group;
#   * keeps the model, dictionary, loss, augmentation chain and view policy of
#     HEART's general task byte-for-byte (the view builder is inherited from
#     `unimol_contrastive_continual._build_view`), so a General checkpoint
#     loads unchanged and the objective is identical across arms;
#   * builds FIXED, fully enumerated validation splits shared by both arms:
#       valid          virtual Ugi held-out            (best-checkpoint metric)
#       valid_lnpdb    LNPDB held-out                  (if supplied)
#       valid_general  general ligand valid.lmdb       (retention monitor)
#     Validation is never source-scheduled: a held-out set must be a fixed
#     manifest, identical in both arms.
#
# If a replay experiment is wanted later, set the SAME
# `--general-presentation-fraction` in both arms and give that experiment its
# own run name. Do not add replay to one arm only.

import json
import logging
import os

from unicore.tasks import register_task
from unimol.data import Add2DConformerDataset
from unimol.data.source_weighted_dataset import (
    ConcatLMDBDataset,
    ReplayDerivationError,
    SourceWeightedLMDBDataset,
    arm_presentation_fractions,
    count_lmdb_records,
    load_ugi_molecular_split,
    cumulative_source_total,
    derive_general_replay_fraction,
    schedule_quantisation_bound,
    summed_schedule_totals,
)
from unimol.tasks.unimol_contrastive import PairSampledNestedDictionaryDataset
from unimol.tasks.unimol_contrastive_continual import UniMolTaskContrastiveContinual

logger = logging.getLogger(__name__)

VIRTUAL = "virtual_ugi"
LNPDB = "lnpdb"
GENERAL = "general"

TRAIN_SPLIT = "train"
VALID_SPLITS = {"valid": VIRTUAL, "valid_lnpdb": LNPDB, "valid_general": GENERAL}


@register_task("unimol_contrastive_lipid_sources")
class UniMolTaskContrastiveLipidSources(UniMolTaskContrastiveContinual):
    """Source-weighted lipid continual pretraining with derived General replay.

    Production (`--general-replay-mode reference-weights`) follows the
    LUMI-lab three-stage framework: general pretraining, then lipid-domain
    continual pretraining WITH General replay, then supervised fine-tuning.
    Both arms replay General at the same derived fraction; the LNPDB
    intervention is taken from the virtual Ugi share.
    """

    @staticmethod
    def add_args(parser):
        UniMolTaskContrastiveContinual.add_args(parser)
        parser.add_argument("--ugi-molecular-split", default=None)
        parser.add_argument("--ugi-molecular-split-sha256", default=None)
        parser.add_argument(
            "--lnpdb-presentation-fraction", type=float, default=0.0,
            help="CMRI_model: fraction of MOLECULE PRESENTATIONS per contrastive group taken from "
                 "LNPDB. 0.0 = arm A (CMRI_model-Ugi); 0.05 = arm B (CMRI_model-Ugi-LNPDB). This "
                 "is NOT a LUMI per-epoch data weight.")
        parser.add_argument(
            "--general-presentation-fraction", type=float, default=0.0,
            help="CMRI_model: general-replay presentation fraction, used ONLY with "
                 "--general-replay-mode explicit. Production uses "
                 "--general-replay-mode reference-weights, which DERIVES this from the "
                 "measured record counts and ignores this value.")
        parser.add_argument(
            "--general-replay-mode", choices=["explicit", "reference-weights"],
            default="explicit",
            help="how the General replay fraction is obtained. 'reference-weights' (the "
                 "PRODUCTION setting) derives it from the LUMI-lab reference data weights and "
                 "the measured training-eligible record counts: "
                 "p_general = floor(wG*N_general)/(floor(wG*N_general)+floor(wV*N_virtual)). "
                 "'explicit' (the default, for pilots and local tests) honours "
                 "--general-presentation-fraction and preserves historical behaviour.")
        parser.add_argument(
            "--general-reference-weight", type=float, default=0.5,
            help="LUMI-lab reference DATA WEIGHT for the general source (not a batch "
                 "percentage). Reference value 0.5.")
        parser.add_argument(
            "--virtual-reference-weight", type=float, default=1.0,
            help="LUMI-lab reference DATA WEIGHT for the virtual Ugi source. Reference 1.0.")
        parser.add_argument(
            "--general-record-count", type=int, default=None,
            help="override the counted general training records (preflight/testing only; "
                 "production counts the real LMDBs)")
        parser.add_argument(
            "--virtual-record-count", type=int, default=None,
            help="override the counted virtual Ugi training records (preflight/testing only)")
        parser.add_argument(
            "--lnpdb-splits", default=None,
            help="splits.json of the finalised LNPDB LMDB set (train/valid lists)")
        parser.add_argument(
            "--lnpdb-lmdb", default=None,
            help="comma-separated LNPDB LMDB files for every split (local smoke tests only)")
        parser.add_argument(
            "--lnpdb-3d-view", default=None,
            help="validated LNPDB 3D-prefix index; excludes stored 2D fallback slots")
        parser.add_argument(
            "--source-virtual-epoch-groups", type=int, default=5000,
            help="contrastive groups in one virtual epoch of the training index space. The index "
                 "space is this many groups; later epochs continue the schedule through "
                 "set_epoch(), which is VERIFIED at load time. Raising this to the full update "
                 "budget removes the dependency at the cost of a large Uni-Core index array "
                 "(89.6M int64 at 200000 x 448).")
        parser.add_argument(
            "--source-mixture-report", default=None,
            help="write the realised source schedule and exposure report to this JSON file")
        parser.add_argument(
            "--require-source-fraction-tolerance", type=float, default=1e-6,
            help="refuse to start if the schedule's realised fraction over the schedule horizon "
                 "deviates from the requested fraction by more than this")
        parser.add_argument(
            "--source-schedule-horizon-updates", type=int, default=None,
            help="CMRI_model: the update budget the source-fraction contract is defined over "
                 "(the production run, 200000). Defaults to --max-update. The arm launchers "
                 "pass the PRODUCTION budget even when this invocation stops earlier (a smoke "
                 "run, or segment 1 of the early-checkpoint workflow), because those runs "
                 "execute a PREFIX of the same deterministic schedule: the tolerance is checked "
                 "over the horizon, and the prefix is checked to be exactly the integer "
                 "schedule. Must be >= --max-update.")

    # ------------------------------------------------------------------ helpers
    def _planned_groups(self):
        """Contrastive groups the configured run will consume (1 per update x update_freq)."""
        max_update = int(getattr(self.args, "max_update", 0) or 0)
        freq = getattr(self.args, "update_freq", [1])
        freq = int(freq[0]) if isinstance(freq, (list, tuple)) and freq else int(freq or 1)
        return max(1, max_update * max(1, freq))

    def _horizon_groups(self, planned_groups):
        """Groups of the run the source-fraction contract is defined over."""
        horizon = getattr(self.args, "source_schedule_horizon_updates", None)
        if horizon is None:
            return planned_groups
        freq = getattr(self.args, "update_freq", [1])
        freq = int(freq[0]) if isinstance(freq, (list, tuple)) and freq else int(freq or 1)
        horizon_groups = int(horizon) * max(1, freq)
        if horizon_groups < planned_groups:
            raise ValueError(
                "--source-schedule-horizon-updates %d covers %d groups but this run plans %d "
                "(--max-update x --update-freq). The horizon is the full production budget; "
                "a run cannot be longer than it." % (int(horizon), horizon_groups, planned_groups))
        return horizon_groups

    def _group_size(self):
        size = int(getattr(self.args, "batch_size", 0) or 0)
        if size < 2:
            raise ValueError("--batch-size must be >= 2: the contrastive group size IS the batch "
                             "size for this task (448 for the H200 arms)")
        return size

    def _ugi_molecular_partition(self):
        path = getattr(self.args, "ugi_molecular_split", None)
        sha = getattr(self.args, "ugi_molecular_split_sha256", None)
        if not path and not sha:
            return None
        if not path or not sha or not getattr(self.args, "lipid_splits", None):
            raise ValueError("molecular split requires path, SHA-256 and original --lipid-splits")
        if not getattr(self, "_ugi_partition_cache", None):
            self.lipid_lmdbs("train")
            self.lipid_lmdbs("valid")
            self._ugi_partition_cache = load_ugi_molecular_split(self.args.lipid_splits, path, sha)
        return self._ugi_partition_cache

    def _source_lmdbs(self, source, split):
        """LMDB paths of one source for one split, or [] when not configured."""
        if source == GENERAL:
            path = os.path.join(self.args.data, "%s.lmdb" % ("valid" if split != TRAIN_SPLIT
                                                             else "train"))
            if not os.path.isfile(path):
                raise FileNotFoundError("general dataset not found: %s" % path)
            return [path], {}
        if source == VIRTUAL:
            partition = self._ugi_molecular_partition()
            if partition is not None:
                return partition["paths"], {"molecular_split_sha256": partition["sha256"],
                    "molecular_split_seed": partition["seed"],
                    "n_train": partition["n_train"], "n_valid": partition["n_valid"]}
            paths, meta = self.lipid_lmdbs(split if split == TRAIN_SPLIT else "valid")
            return paths, meta
        if source == LNPDB:
            if getattr(self.args, "lnpdb_splits", None):
                want = split if split == TRAIN_SPLIT else "valid"
                paths, meta = self._load_splits_json(self.args.lnpdb_splits, want)
                if meta.get("smoke") and not getattr(self.args, "allow_smoke_lipid_data", False):
                    raise ValueError("%s: a SMOKE LNPDB dataset; refusing it for training (pass "
                                     "--allow-smoke-lipid-data for local tests only)"
                                     % self.args.lnpdb_splits)
                return paths, meta
            raw = getattr(self.args, "lnpdb_lmdb", None)
            if not raw:
                return [], {}
            paths = [p.strip() for part in str(raw).split(",") for p in part.split(os.pathsep)
                     if p.strip()]
            missing = [p for p in paths if not os.path.isfile(p)]
            if missing:
                raise FileNotFoundError("--lnpdb-lmdb: missing file(s) %s" % missing)
            return paths, {}
        raise ValueError("unknown source %r" % source)

    def _count_training_records(self, source):
        """Training-eligible record count of one source's TRAIN LMDBs."""
        if source == VIRTUAL:
            partition = self._ugi_molecular_partition()
            if partition is not None:
                return partition["n_train"], {"molecular_split_sha256": partition["sha256"],
                                             "n_valid": partition["n_valid"]}
        paths, _meta = self._source_lmdbs(source, TRAIN_SPLIT)
        if not paths:
            raise ReplayDerivationError(
                "cannot count %s records: no training LMDB is configured. The General replay "
                "fraction is DERIVED from real counts and is never defaulted." % source)
        total, per_shard = count_lmdb_records(paths)
        return total, per_shard

    def _derive_replay(self):
        """(p_general, provenance) in reference-weights mode.

        The counts come from the actual training-eligible LMDBs, so both arms
        derive the SAME fraction from the SAME data and their General exposure
        matches by construction. Nothing is hardcoded and nothing is defaulted:
        a missing or invalid input raises.
        """
        n_general = getattr(self.args, "general_record_count", None)
        n_virtual = getattr(self.args, "virtual_record_count", None)
        if self._ugi_molecular_partition() is not None and (n_general is not None or n_virtual is not None):
            raise ValueError("v2 molecular split requires measured replay counts")
        provenance_shards = {}
        if n_general is None:
            n_general, shards = self._count_training_records(GENERAL)
            provenance_shards[GENERAL] = shards
        if n_virtual is None:
            n_virtual, shards = self._count_training_records(VIRTUAL)
            provenance_shards[VIRTUAL] = shards
        p_general, provenance = derive_general_replay_fraction(
            n_general, n_virtual,
            general_weight=float(getattr(self.args, "general_reference_weight", 0.5)),
            virtual_weight=float(getattr(self.args, "virtual_reference_weight", 1.0)))
        provenance["counted_from"] = provenance_shards or "explicit --*-record-count override"
        provenance["general_data_path"] = getattr(self.args, "data", None)
        provenance["virtual_splits_json"] = getattr(self.args, "lipid_splits", None)
        provenance["mode"] = "reference-weights"
        return p_general, provenance

    def _fractions(self):
        """(virtual, lnpdb, general) presentation fractions for this arm.

        PRODUCTION (--general-replay-mode reference-weights): General replay is
        derived from the LUMI-lab reference data weights and the measured
        record counts; LNPDB is a fraction of ALL presentations and replaces
        only virtual ones, so

            arm A: general p, virtual 1.00 - p, lnpdb 0.00
            arm B: general p, virtual 0.95 - p, lnpdb 0.05

        The reference weights are applied EXACTLY ONCE, in the derivation. The
        legacy --general-data-weight / --lipid-data-weight path is not used as
        well; doing both would apply the weights twice.
        """
        f_lnpdb = float(getattr(self.args, "lnpdb_presentation_fraction", 0.0) or 0.0)
        mode = getattr(self.args, "general_replay_mode", "explicit")
        if mode == "reference-weights":
            p_general, provenance = self._derive_replay()
            self._replay_provenance = provenance
            return arm_presentation_fractions(p_general, f_lnpdb)

        f_general = float(getattr(self.args, "general_presentation_fraction", 0.0) or 0.0)
        for name, value in (("--lnpdb-presentation-fraction", f_lnpdb),
                            ("--general-presentation-fraction", f_general)):
            if not 0.0 <= value < 1.0:
                raise ValueError("%s must be in [0, 1), got %g" % (name, value))
        f_virtual = 1.0 - f_lnpdb - f_general
        if f_virtual <= 0.0:
            raise ValueError("the virtual Ugi library would get %g of the presentations; LNPDB + "
                             "general replay must stay below 1.0" % f_virtual)
        self._replay_provenance = {
            "mode": "explicit",
            "p_general": f_general,
            "note": "explicit mode: --general-presentation-fraction was used verbatim. "
                    "Production arms use --general-replay-mode reference-weights.",
        }
        return f_virtual, f_lnpdb, f_general

    def arm_label(self):
        """Display name of this configuration (used in reports, never in paths).

        The production arms are CMRI_model-Ugi and CMRI_model-Ugi-LNPDB, and
        BOTH retain General replay -- the name refers to the lipid-domain
        intervention, not to the absence of replay. A pilot built with explicit
        zero replay keeps a distinct label so historical runs stay
        distinguishable from production ones.
        """
        f_virtual, f_lnpdb, f_general = self._fractions()
        base = "CMRI_model-Ugi-LNPDB" if f_lnpdb > 0.0 else "CMRI_model-Ugi"
        if f_general <= 0.0:
            return base + "-noreplay"
        return base

    # ------------------------------------------------------------------ 3D views
    def _three_d_counts(self, source, paths):
        """Load a validated 3D-prefix index for one source, if configured.

        Reuses the verification of MergedSampledLMDBDataset._load_3d_view by
        delegating to it on a throwaway instance would re-open every shard, so
        the index is read here with the same identity checks it enforces:
        the view must name this LMDB root, its manifest/splits/quality hashes
        must match, and each per-shard index must match the shard's record
        count and sha256.
        """
        view = {VIRTUAL: getattr(self.args, "lipid_3d_view", None),
                LNPDB: getattr(self.args, "lnpdb_3d_view", None)}.get(source)
        splits = {VIRTUAL: getattr(self.args, "lipid_splits", None),
                  LNPDB: getattr(self.args, "lnpdb_splits", None)}.get(source)
        if not view:
            return None
        if not splits:
            raise ValueError("a 3D view for %s requires its splits.json" % source)
        import hashlib

        def digest(path):
            h = hashlib.sha256()
            with open(path, "rb") as stream:
                for part in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                    h.update(part)
            return h.hexdigest()

        view_path = os.path.realpath(view)
        root = os.path.dirname(os.path.realpath(splits))
        with open(view_path, encoding="utf-8") as stream:
            meta = json.load(stream)
        if (meta.get("data_index_validated") is not True
                or not meta.get("all_molecules_with_ge_1_3d_kept")
                or os.path.realpath(meta.get("source_lmdb_dir", "/INVALID")) != root):
            raise ValueError("%s 3D view is not the validated index for %s" % (source, root))
        for fname, key in (("manifest.json", "source_manifest_sha256"),
                           ("splits.json", "source_splits_sha256"),
                           ("quality_report.json", "source_quality_report_sha256")):
            candidate = os.path.join(root, fname)
            if digest(candidate) != meta.get(key):
                raise ValueError("%s 3D-view source identity mismatch: %s" % (source, fname))
        rows = {row["lmdb"]: row for row in (meta.get("shards") or [])}
        out = {}
        for path in paths:
            rel = os.path.relpath(os.path.realpath(path), root)
            row = rows.get(rel)
            if row is None:
                raise ValueError("%s shard absent from the verified 3D-view index: %s"
                                 % (source, rel))
            index_path = os.path.realpath(os.path.join(os.path.dirname(view_path), row["index"]))
            if os.path.commonpath([os.path.dirname(view_path), index_path]) \
                    != os.path.dirname(view_path):
                raise ValueError("3D index path escapes the view root")
            with open(index_path, "rb") as stream:
                data = stream.read()
            if hashlib.sha256(data).hexdigest() != row["index_sha256"]:
                raise ValueError("3D index hash invalid: %s" % rel)
            if any(n < 1 or n > 10 for n in data):
                raise ValueError("3D index counts out of range 1..10: %s" % rel)
            out[path] = data
        return out

    # ------------------------------------------------------------------ dataset
    def load_dataset(self, split, combine=False, **kwargs):
        if split == TRAIN_SPLIT:
            raw_dataset, report = self._build_train_source(split)
            # Keep a handle on the sampler itself: `raw_dataset` is rebound to
            # the Add2DConformerDataset wrapper below, and the epoch check must
            # read the SAMPLER's offset after going through the full chain.
            self._train_sampler = raw_dataset
        elif split in VALID_SPLITS:
            raw_dataset, report = self._build_valid_source(split)
        else:
            raise KeyError("unknown split %r; this task serves %s"
                           % (split, [TRAIN_SPLIT] + sorted(VALID_SPLITS)))

        if getattr(self.args, "source_mixture_report", None):
            path = self.args.source_mixture_report
            if hasattr(raw_dataset, "write_report"):
                raw_dataset.write_report(path, split, extra=report)
            else:
                self._write_plain_report(path, split, report)

        if self.args.mode == "train":
            raw_dataset = Add2DConformerDataset(
                raw_dataset, "smi", "atoms", "coordinates",
                invalid_policy=getattr(self.args, "invalid_smiles_policy", "skip-2d"),
                max_invalid_fraction=getattr(self.args, "max_invalid_smiles_fraction", 0.01),
            )

        views = [self._build_view(raw_dataset, self.args.seed, self.args.seed)]
        if getattr(self.args, "contrastive_view_mode", "identical") == "independent":
            view_seed = self.args.seed + self.args.view_seed_offset
            views.append(self._build_view(raw_dataset, view_seed, view_seed))
        dataset = PairSampledNestedDictionaryDataset(
            *[{"net_input": n, "target": t} for n, t in views])

        # NO EpochShuffleDataset on the training split: shuffling the index
        # space would destroy the exact per-group source composition that the
        # whole design rests on. The task already disables Uni-Core shuffling.
        if split == TRAIN_SPLIT:
            self._verify_epoch_propagation(dataset, self._train_sampler)
        self.datasets[split] = dataset

    def _write_plain_report(self, path, split, report):
        payload = {}
        if os.path.isfile(path):
            try:
                with open(path, encoding="utf-8") as fh:
                    payload = json.load(fh)
            except (ValueError, OSError):
                payload = {}
        payload[split] = report
        directory = os.path.dirname(os.path.abspath(path))
        if directory:
            os.makedirs(directory, exist_ok=True)
        tmp = "%s.tmp.%d" % (path, os.getpid())
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.replace(tmp, path)

    def _build_train_source(self, split):
        f_virtual, f_lnpdb, f_general = self._fractions()
        group_size = self._group_size()
        planned_groups = self._planned_groups()
        virtual_epoch = max(1, int(getattr(self.args, "source_virtual_epoch_groups", 5000)))

        # ORDER MATTERS: the LAST source absorbs the integer rounding residual
        # of every group. General and LNPDB are therefore scheduled exactly and
        # the VIRTUAL library absorbs the rounding, which gives two properties
        # the comparison depends on:
        #
        #   * General replay is identical in both arms GROUP BY GROUP, not just
        #     cumulatively -- if General absorbed the residual instead, arm A
        #     and arm B would differ by +-1 General molecule per group because
        #     their LNPDB counts differ;
        #   * the exact 22/23-per-448 LNPDB schedule is preserved.
        #
        # Virtual is also the semantically right absorber: LNPDB presentations
        # REPLACE virtual ones at a fixed budget.
        wanted = [(GENERAL, f_general), (LNPDB, f_lnpdb), (VIRTUAL, f_virtual)]
        sources, metas, three_d = [], {}, {}
        for name, fraction in wanted:
            if fraction <= 0.0:
                # A zero-fraction source is omitted entirely: no shards opened,
                # no file descriptors, and nothing can leak into the mixture.
                continue
            paths, meta = self._source_lmdbs(name, split)
            if not paths:
                raise ValueError(
                    "source %r has fraction %g but no LMDB was configured. Arm B needs "
                    "--lnpdb-splits (preferred) or --lnpdb-lmdb; the ratio is NEVER adjusted "
                    "automatically when data is missing." % (name, fraction))
            metas[name] = {k: v for k, v in (meta or {}).items() if k != "shards"}
            counts = self._three_d_counts(name, paths)
            if counts:
                three_d[name] = counts
            spec = {"name": name, "lmdbs": paths, "fraction": fraction}
            if name == VIRTUAL:
                partition = self._ugi_molecular_partition()
                if partition is not None:
                    spec["exclude_ordinals"] = partition["validation_ordinals"]
            sources.append(spec)

        dataset = SourceWeightedLMDBDataset(
            sources, group_size=group_size, n_groups=virtual_epoch, seed=self.args.seed,
            max_open_envs=getattr(self.args, "max_open_lmdb_envs", 64),
            three_d_counts=three_d or None)

        horizon_groups = self._horizon_groups(planned_groups)
        tol = float(getattr(self.args, "require_source_fraction_tolerance", 1e-6))
        realised, schedule_check = self._check_schedule(
            dataset, group_size, planned_groups, horizon_groups, tol)

        report = dict(dataset.exposure_report())
        report.update({
            "arm_label": self.arm_label(),
            "task": "unimol_contrastive_lipid_sources",
            "general_replay": f_general > 0.0,
            "general_replay_fraction": f_general,
            "general_replay_derivation": getattr(self, "_replay_provenance", None),
            "requested_fractions": {VIRTUAL: f_virtual, LNPDB: f_lnpdb, GENERAL: f_general},
            "cumulative_general_presentations_for_this_run":
                cumulative_source_total(planned_groups, group_size, f_general),
            "cumulative_lnpdb_presentations_for_this_run":
                cumulative_source_total(planned_groups, group_size, f_lnpdb),
            "planned_groups_for_this_run": planned_groups,
            "planned_presentations_for_this_run": planned_groups * group_size,
            "schedule_horizon_groups": horizon_groups,
            "schedule_horizon_presentations": horizon_groups * group_size,
            "virtual_epoch_groups": virtual_epoch,
            "realised_fraction_over_schedule_horizon": realised,
            "schedule_check": schedule_check,
            "source_meta": metas,
            "contrastive_view_mode": getattr(self.args, "contrastive_view_mode", None),
            "fixed_training_budget_note":
                "LNPDB presentations REPLACE virtual Ugi presentations at a fixed budget of %d "
                "updates x %d molecules. Arm B does not train longer than arm A."
                % (int(getattr(self.args, "max_update", 0) or 0), group_size),
        })
        for line in dataset.mixture_summary().splitlines():
            logger.info("%s", line)
        logger.info("arm %s: %d planned groups (horizon %d), realised fractions over the horizon %s",
                    report["arm_label"], planned_groups, horizon_groups,
                    {k: round(v, 9) for k, v in realised.items()})
        return dataset, report

    @staticmethod
    def _check_schedule(dataset, group_size, planned_groups, horizon_groups, tol):
        """Two checks, kept apart because they answer different questions.

        1. THE CONTRACT, over the schedule horizon (the production budget):
           the realised fraction of every source must match the requested one
           to within ``tol`` (production 1e-6, never relaxed). The totals are
           obtained by summing the per-group integer counts, and must equal
           the closed form floor(N*f) exactly.

        2. THIS INVOCATION, which may be a prefix of the horizon (a smoke run,
           or segment 1 of the early-checkpoint workflow): its per-source
           totals must be EXACTLY the integer schedule, floor(N_p*f) for the
           scheduled sources and the remainder for the absorber. That is an
           integer equality, stricter than any tolerance. Its realised
           fraction is reported together with the quantisation bound
           (n_sources-1)/N_p; it is not compared with ``tol`` because, when
           1/N_p > tol, NO integer allocation of N_p presentations can meet
           ``tol`` -- the deviation is rounding, not a sampler defect.
        """
        names = dataset.source_names
        fractions = dataset.fractions

        def exact_totals(n_groups):
            summed = summed_schedule_totals(n_groups, group_size, fractions)
            closed = [cumulative_source_total(n_groups, group_size, f) for f in fractions[:-1]]
            closed.append(n_groups * group_size - sum(closed))
            if summed != closed:
                raise AssertionError(
                    "the per-group schedule sums to %s over %d groups but the closed form gives "
                    "%s; the integer schedule is not telescoping" % (summed, n_groups, closed))
            return summed

        n_h = horizon_groups * group_size
        totals_h = exact_totals(horizon_groups)
        realised = {name: totals_h[si] / float(n_h) for si, name in enumerate(names)}
        for si, name in enumerate(names):
            if abs(realised[name] - fractions[si]) > tol:
                raise ValueError(
                    "source %r: the integer group schedule realises %.9f of the presentations "
                    "over the %d-group horizon of %d but %.9f was requested (tolerance %g; the "
                    "rounding bound at this horizon is %.3g). Report this as a blocker; do not "
                    "silently change the ratio or the training budget."
                    % (name, realised[name], horizon_groups, group_size, fractions[si], tol,
                       schedule_quantisation_bound(n_h, len(names))))

        n_p = planned_groups * group_size
        totals_p = exact_totals(planned_groups)
        bound_p = schedule_quantisation_bound(n_p, len(names))
        prefix = {}
        for si, name in enumerate(names):
            frac = totals_p[si] / float(n_p)
            dev = abs(frac - fractions[si])
            if dev >= bound_p + 1e-15:
                raise AssertionError(
                    "source %r: %d presentations over the %d planned groups deviate by %.3g, "
                    "beyond the rounding bound %.3g" % (name, totals_p[si], planned_groups, dev,
                                                        bound_p))
            prefix[name] = {"presentations": totals_p[si], "realised_fraction": frac,
                            "deviation": dev}
        check = {
            "tolerance": tol,
            "horizon_groups": horizon_groups,
            "horizon_presentations": n_h,
            "horizon_quantisation_bound": schedule_quantisation_bound(n_h, len(names)),
            "horizon_presentations_per_source": dict(zip(names, totals_h)),
            "this_invocation_groups": planned_groups,
            "this_invocation_is_prefix": planned_groups < horizon_groups,
            "this_invocation_quantisation_bound": bound_p,
            "this_invocation_tolerance_attainable": bound_p <= tol,
            "this_invocation": prefix,
            "note": "The tolerance is the contract over the horizon (production budget). A "
                    "shorter invocation executes the first groups of the SAME schedule; its "
                    "totals are verified to be exactly the integer schedule, and its deviation "
                    "from the target is rounding only (< the quantisation bound).",
        }
        if planned_groups < horizon_groups:
            logger.info("this invocation runs %d of the %d horizon groups (a prefix of the same "
                        "schedule); prefix deviation is rounding only, bound %.3g",
                        planned_groups, horizon_groups, bound_p)
        return realised, check

    def _build_valid_source(self, split):
        source = VALID_SPLITS[split]
        paths, meta = self._source_lmdbs(source, split)
        if not paths:
            raise KeyError(
                "validation split %r needs %s data (configure it, or drop %r from "
                "--valid-subset). An arm must not silently evaluate on fewer held-out sets "
                "than the arm it is compared with." % (split, source, split))
        counts = self._three_d_counts(source, paths)
        partition = self._ugi_molecular_partition() if source == VIRTUAL else None
        dataset = ConcatLMDBDataset(
            paths, name=split,
            selected_ordinals=partition["validation_ordinals"] if partition is not None else None, max_open_envs=getattr(self.args, "max_open_lmdb_envs", 64),
            three_d_counts=({i: counts[p] for i, p in enumerate(paths) if p in counts}
                            if counts else None))
        report = {
            "split": split,
            "source": source,
            "kind": ("FIXED molecule-level held-out manifest, seeded random order"
                     if partition is not None else
                     "FIXED fully enumerated held-out manifest (never source-scheduled)"),
            "n_records": len(dataset),
            "n_lmdb_shards": len(paths),
            "manifest_digest": dataset.manifest_digest(),
            "source_meta": {k: v for k, v in (meta or {}).items() if k != "shards"},
            "matched_across_arms":
                "Both CMRI_model arms must receive an identical manifest_digest for this split; "
                "the launcher records it and a mismatch invalidates the comparison.",
        }
        logger.info("split %s: %s held-out, %d records across %d shard(s), digest %s",
                    split, source, len(dataset), len(paths), report["manifest_digest"][:16])
        dataset.close()
        return dataset, report

    # ------------------------------------------------------------------ epoch wiring
    def _verify_epoch_propagation(self, dataset, raw_source):
        """Fail loudly if `set_epoch` cannot reach the source-weighted sampler.

        The training index space holds one virtual epoch of groups. Epoch 2
        must continue the schedule rather than replay epoch 1's molecules,
        which only works if Uni-Core's `set_epoch` propagates down the
        wrapper chain to `SourceWeightedLMDBDataset.set_epoch`. That depends
        on every wrapper in between forwarding it, so it is checked here
        instead of assumed.
        """
        if not hasattr(raw_source, "set_epoch") or not hasattr(raw_source, "epoch_group_offset"):
            raise RuntimeError("expected the SourceWeightedLMDBDataset itself (with set_epoch and "
                               "epoch_group_offset), got %s. Pass the sampler, not a wrapper."
                               % type(raw_source).__name__)
        active_epoch = raw_source.epoch
        dataset.set_epoch(1)
        before = raw_source.epoch_group_offset()
        try:
            dataset.set_epoch(2)
            after = raw_source.epoch_group_offset()
            # a constructor-style set_epoch(None) must not reset the active epoch
            dataset.set_epoch(None)
            after_none = raw_source.epoch_group_offset()
        finally:
            # restore the WHOLE chain (every wrapper caches its own epoch)
            dataset.set_epoch(active_epoch)
        if after_none != after:
            raise RuntimeError(
                "set_epoch(None) moved the source schedule from offset %r to %r; a wrapper "
                "constructor would restart a resumed run's schedule" % (after, after_none))
        expected = raw_source.n_groups
        if after != expected or before != 0:
            raise RuntimeError(
                "set_epoch() does not reach the source-weighted sampler (offset %r -> %r, "
                "expected 0 -> %d). Epoch 2 would replay epoch 1's molecules. Re-run with "
                "--source-virtual-epoch-groups equal to the full update budget (max_update x "
                "update_freq) so the whole run fits in one epoch, and report this as a blocker."
                % (before, after, expected))
        planned = self._planned_groups()
        if planned > raw_source.n_groups:
            logger.info("training index space holds %d groups; the run needs %d, so it will span "
                        "%d virtual epochs (the schedule continues across them)",
                        raw_source.n_groups, planned,
                        -(-planned // raw_source.n_groups))

    def disable_shuffling(self) -> bool:
        # Inherited from UniMolTaskContrastive, restated because the exact
        # per-group source composition depends on it.
        return True
