# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# CMRI_model: molecule-level, source-weighted sampling with an EXACT per-group
# source composition.
#
# WHY A NEW DATASET AND NOT `--general-data-weight` / `--lipid-data-weight`
# ------------------------------------------------------------------------
# `merged_sampling_dataset.MergedSampledLMDBDataset` implements LUMI's
# `data_weights` semantics: weight[i] subsamples `int(len(keys_i) * w_i)`
# records of dataset i per epoch. That is a fraction OF THAT DATASET, not a
# mixing ratio, and the realised mini-batch fraction is whatever
# n_sampled_i / sum(n_sampled) happens to be. It also rejects weight 0, so it
# cannot express an exact per-group General share, and it cannot express
# "exactly 5% of
# every contrastive group comes from LNPDB".
#
# Raw concatenation of the proposed counts gives 11,571 / (15,152,801 + 11,571)
# = 0.0763% LNPDB -- less than one LNPDB molecule per 448-molecule group, i.e.
# most contrastive groups would contain none at all. The researcher's design
# is 5% LNPDB / 95% virtual Ugi BY MOLECULE PRESENTATIONS, so the fraction has
# to be imposed on the sampler, not inherited from the dataset sizes.
#
# WHAT THIS CLASS GUARANTEES
# --------------------------
# * A fixed index space of `n_groups * group_size` molecule presentations.
#   `group_size` is the contrastive group size (= `--batch-size`, 448).
# * Per group, an INTEGER number of molecules from each source, from a
#   deterministic schedule whose running total matches the requested fraction
#   to within one molecule at every group boundary:
#
#       count_s(g) = floor((g + 1) * group_size * f_s) - floor(g * group_size * f_s)
#
#   At f = 0.05 and group_size = 448 this yields 22, 23, 22, 23, 22, ...
#   (448 * 0.05 = 22.4), and over 200,000 groups exactly 4,480,000 LNPDB
#   presentations -- 5.000000% -- with no group ever at 0% or 10%.
# * No physical record duplication: the LMDBs are untouched and nothing is
#   copied. Repetition across the run is sampling WITH replacement BETWEEN
#   groups (a pool of 11,571 identities cannot fill 4.48M presentations any
#   other way); WITHIN one group each source draws DISTINCT record indexes
#   (sampling without replacement), so no molecule can be its own in-group
#   negative. See `exposure_report()` for the expected repeats per identity.
# * Deterministic and resume-safe: group g's draw comes from
#   `np.random.default_rng([seed, source_index, g])` only. It does not depend
#   on iteration order, on the global NumPy RNG, on how many workers there
#   are, or on where a job resumed.
# * Bounded memory and file descriptors: no per-epoch index array is
#   materialised (the full index space is 89.6M presentations at 200k x 448);
#   group draws are computed on demand and LRU-cached. LMDB environments use
#   the same per-process LRU / post-fork policy as
#   MergedSampledLMDBDataset (patches H3/H6).
#
# IMPORTANT ORDERING ASSUMPTION (checked, not assumed)
# ----------------------------------------------------
# The exact per-group composition only reaches the model if mini-batch k is
# exactly index range [k * group_size, (k+1) * group_size). That holds when
# `--batch-size == group_size`, the task disables shuffling, and no
# EpochShuffleDataset wraps the index space -- which is how
# `unimol_contrastive_lipid_sources` builds the training split.
# `pretrain/tools/check_source_sampler.py` builds the REAL Uni-Core batch
# iterator and verifies the realised composition of the first batches before
# any job is submitted. Do not change the ordering without re-running it.

import hashlib
import json
import logging
import math
import os
import pickle
from collections import OrderedDict
from functools import lru_cache

import lmdb
import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_MAX_OPEN_ENVS = 64


# One read-only environment per canonical path in each process. Both v2
# partitions may access the same physical shard.
_SHARED_ENVS = {}
_SHARED_PID = os.getpid()


class _ReadOnlyEnvLease:
    def __init__(self, path):
        global _SHARED_PID, _SHARED_ENVS
        self.closed = True
        pid = os.getpid()
        if _SHARED_PID != pid:
            # Never use an inherited LMDB environment in a worker.
            _SHARED_ENVS = {}
            _SHARED_PID = pid
        self.path = os.path.realpath(path)
        self.pid = pid
        if self.path not in _SHARED_ENVS:
            _SHARED_ENVS[self.path] = [lmdb.open(self.path, subdir=False,
                readonly=True, lock=False, readahead=False, meminit=False,
                max_readers=256), 0]
        entry = _SHARED_ENVS[self.path]
        entry[1] += 1
        self.env = entry[0]
        self.closed = False

    def begin(self, *args, **kwargs):
        if self.closed or self.pid != os.getpid():
            raise RuntimeError("LMDB lease closed or inherited across fork")
        return self.env.begin(*args, **kwargs)

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.pid == os.getpid() == _SHARED_PID:
            entry = _SHARED_ENVS[self.path]
            entry[1] -= 1
            if entry[1] == 0:
                del _SHARED_ENVS[self.path]
                entry[0].close()
        self.env = None

    def __del__(self):
        self.close()


def deterministic_group_counts(group_index, group_size, fractions):
    """Integer per-source counts for one group; the schedule described above.

    ``fractions`` is a list of target presentation fractions summing to 1.0.
    The last source absorbs the rounding residual so the counts always sum to
    exactly ``group_size``.

    Returns a list of ints, one per source.
    """
    g = int(group_index)
    n = int(group_size)
    counts = []
    for f in fractions[:-1]:
        counts.append(int(np.floor((g + 1) * n * f)) - int(np.floor(g * n * f)))
    used = sum(counts)
    if used > n:
        raise ValueError("source schedule overflowed group %d: %s > %d" % (g, counts, n))
    counts.append(n - used)
    return counts


def cumulative_source_total(n_groups, group_size, fraction):
    """Total presentations a source receives over ``n_groups`` under the schedule."""
    return int(np.floor(int(n_groups) * int(group_size) * float(fraction)))


def summed_schedule_totals(n_groups, group_size, fractions, start_group=0):
    """Per-source presentation totals over groups [start, start + n_groups),
    obtained by SUMMING the per-group integer counts -- the schedule the
    sampler actually executes -- rather than by the closed form.

    Vectorised; the arithmetic is the same float64 expression as
    `deterministic_group_counts`, so the sum is exactly what the sampler
    delivers. The last source absorbs the residual, as in the sampler.
    """
    g = np.arange(int(start_group), int(start_group) + int(n_groups), dtype=np.int64)
    n = int(group_size)
    totals = []
    for f in fractions[:-1]:
        per_group = (np.floor((g + 1) * n * float(f)).astype(np.int64)
                     - np.floor(g * n * float(f)).astype(np.int64))
        if (per_group < 0).any():
            raise ValueError("negative per-group count in the schedule")
        totals.append(int(per_group.sum()))
    totals.append(int(n_groups) * n - sum(totals))
    return totals


def schedule_quantisation_bound(n_presentations, n_sources):
    """Largest deviation the integer schedule can have from the requested
    fractions over ``n_presentations``, from rounding alone.

    A scheduled source receives floor(N*f) presentations, so its realised
    fraction is below f by less than 1/N. The residual source absorbs the
    other sources' rounding, so it is above its target by less than
    (n_sources - 1)/N. No integer allocation of N presentations can do better
    than (distance of N*f to the nearest integer)/N, so a tolerance smaller
    than this bound is unattainable at that N -- for ANY sampler.
    """
    return max(1, int(n_sources) - 1) / float(n_presentations)


class ReplayDerivationError(ValueError):
    """The General replay fraction could not be derived. Never defaulted."""


def count_lmdb_records(paths):
    """Training-eligible record count of these LMDB shards.

    Reads `stat()["entries"]` only -- no record is decoded, so this is cheap
    enough to run at preflight on the 18.8M-record General set.
    """
    import lmdb

    total, per_shard = 0, []
    for path in paths:
        if not os.path.isfile(path):
            raise ReplayDerivationError("LMDB not found: %s" % path)
        env = _ReadOnlyEnvLease(path)
        try:
            with env.begin() as txn:
                n = int(txn.stat()["entries"])
        finally:
            env.close()
        if n <= 0:
            raise ReplayDerivationError("%s has no records" % path)
        per_shard.append({"lmdb": path, "records": n})
        total += n
    if total <= 0:
        raise ReplayDerivationError("no records across %d shard(s)" % len(paths))
    return total, per_shard


def _ugi_inventory(splits_path):
    """Canonical physical shard order, independent of old split membership."""
    splits_path = os.path.realpath(splits_path)
    root = os.path.dirname(splits_path)
    with open(splits_path, "rb") as f:
        raw = f.read()
    meta = json.loads(raw)
    if meta.get("complete") is not True or meta.get("smoke"):
        raise ValueError("Ugi source splits are not final production data")
    paths = sorted(os.path.realpath(os.path.join(root, p))
                   for p in meta["train"] + meta["valid"])
    if not paths or len(paths) != len(set(paths)):
        raise ValueError("Ugi inventory has duplicate or missing shards")
    if any(os.path.commonpath([root, p]) != root for p in paths):
        raise ValueError("Ugi shard outside source root")
    with open(os.path.join(root, "manifest.json"), "rb") as f:
        manifest_raw = f.read()
    if hashlib.sha256(manifest_raw).hexdigest() != meta["manifest_sha256"]:
        raise ValueError("Ugi original manifest hash mismatch")
    manifest = json.loads(manifest_raw)
    expected = {os.path.realpath(os.path.join(root, row["lmdb"])): int(row["n_records"])
                for row in manifest["shards"]}
    if (manifest.get("complete") is not True or manifest.get("smoke") or len(expected) != len(manifest["shards"])
            or set(paths) != set(expected)):
        raise ValueError("Ugi shard inventory does not match final manifest")
    total, rows = count_lmdb_records(paths)
    sizes = [row["records"] for row in rows]
    if (sizes != [expected[p] for p in paths] or total != int(manifest["n_records"])
            or any(sum(expected[os.path.realpath(os.path.join(root, p))] for p in meta[part])
                   != int(meta["n_records"][part]) for part in ("train", "valid"))):
        raise ValueError("Ugi physical counts differ from original metadata")
    return paths, sizes, hashlib.sha256(raw).hexdigest()


def _checked_ordinals(values, total):
    arr = np.asarray(values)
    if (arr.ndim != 1 or arr.dtype.kind not in "iu" or not 0 < len(arr) < total
            or np.any(arr < 0) or np.any(arr >= total) or len(np.unique(arr)) != len(arr)):
        raise ValueError("invalid or duplicate validation ordinals")
    return arr.astype(np.int64)


def load_ugi_molecular_split(splits_path, molecular_path, expected_sha=None):
    with open(molecular_path, "rb") as f:
        raw = f.read()
    sha = hashlib.sha256(raw).hexdigest()
    if expected_sha is not None and sha != expected_sha:
        raise ValueError("Ugi molecular split SHA-256 mismatch")
    payload = json.loads(raw)
    paths, sizes, source_sha = _ugi_inventory(splits_path)
    root = os.path.dirname(os.path.realpath(splits_path))
    if (payload.get("format") != "ugi-molecule-split-v2"
            or payload.get("source_splits_sha256") != source_sha
            or payload.get("shards") != [{"path": os.path.relpath(p, root), "records": n}
                                        for p, n in zip(paths, sizes)]):
        raise ValueError("Ugi molecular split does not match original physical inventory")
    order = _checked_ordinals(payload["validation_ordinals"], sum(sizes))
    if (len(order) != payload["n_valid"] or sum(sizes) - len(order) != payload["n_train"]
            or not 0 < payload["validation_fraction"] < 1
            or len(order) != round(sum(sizes) * payload["validation_fraction"])):
        raise ValueError("Ugi molecular split count mismatch")
    return {"paths": paths, "sizes": sizes, "validation_ordinals": order,
            "n_train": payload["n_train"], "n_valid": payload["n_valid"],
            "seed": payload["seed"], "sha256": sha}


def _complement_thresholds(excluded, total):
    keys = np.sort(_checked_ordinals(excluded, total))
    return keys - np.arange(len(keys), dtype=np.int64)


def derive_general_replay_fraction(n_general, n_virtual,
                                   general_weight=0.5, virtual_weight=1.0):
    """General replay fraction, DERIVED from the LUMI-lab reference weights.

    LUMI-lab's `data_weights` are per-source DATASET SAMPLING FRACTIONS, not
    batch percentages: weight w_i selects floor(w_i * N_i) records of source i
    per epoch. The realised share of the stream is therefore whatever those
    selected counts imply:

        G_selected = floor(general_weight * N_general)
        V_selected = floor(virtual_weight * N_virtual)
        p_general  = G_selected / (G_selected + V_selected)

    With the reference weights (General 0.5, Virtual 1.0) and the historical
    counts (18,837,320 general / 15,152,801 virtual) this gives
    p_general = 0.38331705... (~38.33%).

    IT IS DERIVED, NEVER HARDCODED. Pass the counts measured from the actual
    training-eligible LMDBs; both arms must use the same counts so their
    General exposure matches. `ReplayDerivationError` is raised on any input
    that cannot produce a valid fraction -- it never falls back to a default,
    because a wrong replay fraction silently changes the experiment.

    Returns (p_general, provenance_dict).
    """
    for label, value in (("n_general", n_general), ("n_virtual", n_virtual)):
        if value is None:
            raise ReplayDerivationError(
                "%s is missing; count the training-eligible records of the actual LMDBs "
                "(no default is assumed)" % label)
        if int(value) != value or int(value) <= 0:
            raise ReplayDerivationError("%s must be a positive integer, got %r" % (label, value))
    for label, value in (("general_weight", general_weight),
                         ("virtual_weight", virtual_weight)):
        if not (0.0 < float(value) <= 1.0):
            raise ReplayDerivationError(
                "%s must be in (0, 1]; the LUMI-lab reference values are General 0.5 and "
                "Virtual 1.0, got %r" % (label, value))

    g_selected = int(math.floor(float(general_weight) * int(n_general)))
    v_selected = int(math.floor(float(virtual_weight) * int(n_virtual)))
    if g_selected <= 0 or v_selected <= 0:
        raise ReplayDerivationError(
            "reference weights select %d general and %d virtual records; both must be > 0"
            % (g_selected, v_selected))
    denominator = g_selected + v_selected
    p_general = g_selected / float(denominator)
    if not (0.0 < p_general < 1.0):
        raise ReplayDerivationError("derived p_general=%r is not in (0, 1)" % p_general)
    return p_general, {
        "n_general_records": int(n_general),
        "n_virtual_records": int(n_virtual),
        "general_reference_weight": float(general_weight),
        "virtual_reference_weight": float(virtual_weight),
        "general_selected_records": g_selected,
        "virtual_selected_records": v_selected,
        "denominator": denominator,
        "p_general": p_general,
        "p_general_percent": 100.0 * p_general,
        "formula": "p_general = floor(w_general * N_general) / "
                   "(floor(w_general * N_general) + floor(w_virtual * N_virtual))",
        "note": "DERIVED from measured training-eligible record counts. Reference weights are "
                "LUMI-lab per-source dataset sampling fractions, NOT batch percentages. They "
                "are applied exactly once, here; the resulting presentation fractions are fed "
                "to the sampler and the legacy --general-data-weight / --lipid-data-weight "
                "path is NOT used as well.",
    }


def arm_presentation_fractions(p_general, lnpdb_fraction):
    """(virtual, lnpdb, general) presentation fractions for one arm.

    LNPDB is a fraction of ALL presentations and replaces only VIRTUAL ones,
    so General exposure is identical in both arms:

        arm A (lnpdb 0.00): general p, virtual 1.00 - p
        arm B (lnpdb 0.05): general p, virtual 0.95 - p
    """
    p = float(p_general)
    f_lnpdb = float(lnpdb_fraction or 0.0)
    if not (0.0 <= f_lnpdb < 1.0):
        raise ReplayDerivationError("lnpdb fraction must be in [0, 1), got %r" % f_lnpdb)
    if not (0.0 <= p < 1.0):
        raise ReplayDerivationError("p_general must be in [0, 1), got %r" % p)
    f_virtual = 1.0 - p - f_lnpdb
    if f_virtual <= 0.0:
        raise ReplayDerivationError(
            "General replay %.6f + LNPDB %.6f leaves %.6f for the virtual Ugi library; the "
            "arm is not trainable. Do not reduce the LNPDB fraction to compensate -- report it."
            % (p, f_lnpdb, f_virtual))
    return f_virtual, f_lnpdb, p


class SourceWeightedLMDBDataset:
    """Grouped, source-weighted mixture of integer-keyed pretraining LMDBs.

    Parameters
    ----------
    sources : list of dict
        ``{"name": str, "lmdbs": [path, ...], "fraction": float}``. ``lmdbs``
        are the shards of that source; a draw first picks a shard with
        probability proportional to its record count, so every molecule of a
        source is equally likely regardless of how it is sharded.
    group_size : int
        Contrastive group size; must equal ``--batch-size``.
    n_groups : int
        Number of groups in the index space. For training this is the number
        of optimizer updates (one group per update at ``update_freq = 1``).
    seed : int
    three_d_counts : dict or None
        ``{source_name: {lmdb_path: bytes}}`` validated 3D-prefix counts, as
        loaded from a Stage-06 view index. When present, a record's stored
        coordinate slots are truncated to its verified 3D prefix, exactly as
        ``MergedSampledLMDBDataset`` does, so a 2D fill-in slot can never be
        sampled as a 3D conformer.
    """

    def __init__(self, sources, *, group_size, n_groups, seed=1,
                 max_open_envs=DEFAULT_MAX_OPEN_ENVS, three_d_counts=None,
                 group_cache=8):
        if not sources:
            raise ValueError("no sources given")
        self.group_size = int(group_size)
        self.n_groups = int(n_groups)
        if self.group_size < 2:
            raise ValueError("group_size must be >= 2 (contrastive negatives come from the group)")
        if self.n_groups < 1:
            raise ValueError("n_groups must be >= 1")
        self.seed = int(seed)

        fractions = [float(s["fraction"]) for s in sources]
        if any(f < 0.0 for f in fractions):
            raise ValueError("source fractions must be >= 0, got %s" % fractions)
        total = sum(fractions)
        if abs(total - 1.0) > 1e-9:
            raise ValueError("source fractions must sum to 1.0, got %.12g (%s). The fractions are "
                             "MOLECULE PRESENTATION fractions per contrastive group, not LUMI "
                             "per-epoch data weights." % (total, fractions))
        self.source_names = [str(s["name"]) for s in sources]
        if len(set(self.source_names)) != len(self.source_names):
            raise ValueError("duplicate source names: %s" % self.source_names)
        self.fractions = fractions

        # --- shard inventory per source (record counts + integer-key check)
        self.db_paths = []            # flat list of every shard
        self.source_of_shard = []     # shard -> source index
        self.shard_sizes = []
        self._source_shards = []      # source -> list of flat shard indexes
        self._source_cdf = []         # source -> cumulative record counts (for shard choice)
        self.source_records = []
        self._source_exclusion_thresholds = []
        for si, src in enumerate(sources):
            paths = [os.path.abspath(p) for p in src["lmdbs"]]
            if not paths:
                raise ValueError("source %r has no LMDB" % self.source_names[si])
            flat = []
            sizes = []
            for path in paths:
                if not os.path.isfile(path):
                    raise FileNotFoundError("%s not found" % path)
                env = self.connect_db(path)
                try:
                    with env.begin() as txn:
                        n = txn.stat()["entries"]
                        if n > 0:
                            for probe in (0, n - 1):
                                if txn.get("{}".format(probe).encode("ascii")) is None:
                                    raise ValueError(
                                        "%s: has %d entries but key b'%d' is missing. This loader "
                                        "requires contiguous ASCII integer keys 0..N-1 (the "
                                        "CMRI_model LMDB key convention); rebuild with "
                                        "pretrain/lipid_library/lmdb_writer.py" % (path, n, probe))
                finally:
                    env.close()
                if n == 0:
                    raise ValueError("%s is empty" % path)
                flat.append(len(self.db_paths))
                self.db_paths.append(path)
                self.source_of_shard.append(si)
                self.shard_sizes.append(n)
                sizes.append(n)
            self._source_shards.append(flat)
            self._source_cdf.append(np.cumsum(np.asarray(sizes, dtype=np.int64)))
            excluded = src.get("exclude_ordinals")
            self._source_exclusion_thresholds.append(None if excluded is None else
                _complement_thresholds(excluded, sum(sizes)))
            self.source_records.append(int(sum(sizes) - (0 if excluded is None else len(excluded))))

        # a source that never contributes is a configuration error, not a silent no-op
        for si, f in enumerate(self.fractions):
            if f > 0.0 and self.source_records[si] == 0:
                raise ValueError("source %r has fraction %g but no records"
                                 % (self.source_names[si], f))

        # --- per-group demand must fit the pool without in-group replacement
        probe_groups = range(min(self.n_groups, 2048))
        self.max_group_counts = [0] * len(sources)
        for g in probe_groups:
            for si, c in enumerate(deterministic_group_counts(g, self.group_size, self.fractions)):
                self.max_group_counts[si] = max(self.max_group_counts[si], c)
        for si, need in enumerate(self.max_group_counts):
            have = self.source_records[si]
            if need > have:
                raise ValueError(
                    "source %r must supply up to %d DISTINCT molecules per group of %d but holds "
                    "only %d records. The requested fraction cannot be honoured without repeating "
                    "a molecule inside one contrastive group (which would make it its own "
                    "negative). Report this blocker and request scientific review -- do not "
                    "silently lower the fraction."
                    % (self.source_names[si], need, self.group_size, have))

        self.three_d_counts = {}
        if three_d_counts:
            for name, mapping in three_d_counts.items():
                if name not in self.source_names:
                    raise ValueError("3D counts given for unknown source %r" % name)
                for path, data in mapping.items():
                    idx = self.db_paths.index(os.path.abspath(path))
                    if len(data) != self.shard_sizes[idx]:
                        raise ValueError("3D index length %d != %d records for %s"
                                         % (len(data), self.shard_sizes[idx], path))
                    self.three_d_counts[idx] = data

        self.max_open_envs = int(max_open_envs)
        if self.max_open_envs < 1:
            raise ValueError("max_open_envs must be >= 1")
        self._envs = OrderedDict()
        self._env_pid = os.getpid()
        self.env_stats = {"opened": 0, "evicted": 0}
        self._len = self.n_groups * self.group_size
        self._group_cache_size = int(group_cache)
        self._group_cache = OrderedDict()
        self._epoch = 1
        self._epoch_offset = 0

        for line in self.mixture_summary().splitlines():
            logger.info("%s", line)

    # ------------------------------------------------------------------ epochs
    def set_epoch(self, epoch, **unused):
        """Continue the schedule into the next virtual epoch.

        The index space holds ``n_groups`` groups. Uni-Core caches the batch
        iterator, so a run longer than one virtual epoch re-iterates the same
        index space; without this offset epoch 2 would replay epoch 1's exact
        molecules. The offset shifts the GLOBAL group index, so both the
        integer source schedule and the per-group RNG continue rather than
        restart, and the realised source fraction stays exact across epoch
        boundaries.

        `unimol_contrastive_lipid_sources` verifies at load time that
        Uni-Core's wrapper chain actually reaches this method.

        ``epoch=None`` is a no-op that keeps the ACTIVE epoch.
        ``Add2DConformerDataset.__init__`` calls ``self.set_epoch(None)`` and
        Uni-Core's ``BaseWrapperDataset.set_epoch`` forwards it here; resetting to epoch 1 on that call would silently
        restart the schedule of a resumed run whenever a wrapper is built.
        """
        if epoch is None:
            return
        epoch = int(epoch)
        if epoch < 1:
            raise ValueError("set_epoch(%r): Uni-Core epochs start at 1" % (epoch,))
        offset = (epoch - 1) * self.n_groups
        if offset != self._epoch_offset:
            self._group_cache.clear()
        self._epoch = epoch
        self._epoch_offset = offset

    def epoch_group_offset(self):
        return self._epoch_offset

    @property
    def epoch(self):
        return self._epoch

    # The batches (index ranges) are identical in every epoch, but the
    # records behind them are not: Uni-Core must call set_epoch() for each
    # epoch, so a cached EpochBatchIterator is never reused across epochs.
    can_reuse_epoch_itr_across_epochs = False

    def global_group_index(self, group_index):
        return self._epoch_offset + int(group_index)

    # ------------------------------------------------------------------ schedule
    def group_counts(self, group_index):
        """Integer per-source counts of the group at this position in the run."""
        return deterministic_group_counts(self.global_group_index(group_index),
                                          self.group_size, self.fractions)

    def _group_draw(self, group_index):
        """(source_index, shard_index, record_index) for each slot of one group.

        Deterministic in (seed, source, global group index) only. Within a
        group each source draws DISTINCT records (no in-group replacement).
        """
        cached = self._group_cache.get(group_index)
        if cached is not None:
            self._group_cache.move_to_end(group_index)
            return cached
        group_index_global = self.global_group_index(group_index)
        counts = self.group_counts(group_index)
        slots = []
        for si, k in enumerate(counts):
            if k <= 0:
                continue
            n = self.source_records[si]
            rng = np.random.default_rng([self.seed, si, int(group_index_global)])
            # distinct global record ordinals within this source, then map to (shard, key)
            if k > n:                                   # guarded in __init__
                raise ValueError("source %r cannot supply %d distinct records"
                                 % (self.source_names[si], k))
            ordinals = rng.choice(n, size=k, replace=False)
            thresholds = self._source_exclusion_thresholds[si]
            if thresholds is not None:
                ordinals = ordinals + np.searchsorted(thresholds, ordinals, side="right")
            cdf = self._source_cdf[si]
            local_shard = np.searchsorted(cdf, ordinals, side="right")
            starts = np.concatenate([[0], cdf[:-1]])
            keys = ordinals - starts[local_shard]
            for j in range(k):
                slots.append((si, self._source_shards[si][int(local_shard[j])], int(keys[j])))
        if len(slots) != self.group_size:
            raise AssertionError("group %d produced %d slots for group_size %d"
                                 % (group_index, len(slots), self.group_size))
        # Interleave the sources deterministically so one group is not
        # "425 Ugi then 23 LNPDB". The contrastive objective is permutation
        # invariant inside a group, but a stable interleave keeps the
        # molecule_diagnostics / debugging output readable and makes the
        # per-slot source assignment reproducible.
        order = np.random.default_rng(
            [self.seed, 0xC3B1, int(group_index_global)]).permutation(len(slots))
        slots = [slots[int(i)] for i in order]
        self._group_cache[group_index] = slots
        while len(self._group_cache) > self._group_cache_size:
            self._group_cache.popitem(last=False)
        return slots

    def source_index_of(self, idx):
        """Source index of one presentation (used by the sampler preflight)."""
        group, slot = divmod(int(idx), self.group_size)
        return self._group_draw(group)[slot][0]

    def locate(self, idx):
        """(source_index, shard_index, record_index) of one presentation."""
        if not 0 <= int(idx) < self._len:
            raise IndexError("index %d outside 0..%d" % (idx, self._len - 1))
        group, slot = divmod(int(idx), self.group_size)
        return self._group_draw(group)[slot]

    # ----------------------------------------------------------------- reporting
    def mixture_counts(self):
        out = []
        for si, name in enumerate(self.source_names):
            planned = cumulative_source_total(self.n_groups, self.group_size, self.fractions[si])
            out.append({
                "name": name,
                "target_presentation_fraction": self.fractions[si],
                "n_lmdb_shards": len(self._source_shards[si]),
                "n_unique_records": self.source_records[si],
                "max_molecules_per_group": self.max_group_counts[si],
                "planned_presentations_over_run": planned,
                "realised_fraction_over_run": planned / self._len if self._len else 0.0,
                "expected_presentations_per_identity":
                    (planned / self.source_records[si]) if self.source_records[si] else None,
            })
        # the last source absorbs the residual, so recompute its planned total exactly
        others = sum(c["planned_presentations_over_run"] for c in out[:-1])
        out[-1]["planned_presentations_over_run"] = self._len - others
        out[-1]["realised_fraction_over_run"] = out[-1]["planned_presentations_over_run"] / self._len
        if self.source_records[-1]:
            out[-1]["expected_presentations_per_identity"] = (
                out[-1]["planned_presentations_over_run"] / self.source_records[-1])
        return out

    def exposure_report(self):
        """Per-source exposure: presentations, repeats per identity, and the caveat."""
        return {
            "group_size": self.group_size,
            "n_groups": self.n_groups,
            "total_molecule_presentations": self._len,
            "seed": self.seed,
            "schedule": "count_s(g) = floor((g+1)*group_size*f_s) - floor(g*group_size*f_s)",
            "within_group_sampling": "without replacement per source (distinct records; no "
                                     "molecule is its own in-group negative)",
            "between_group_sampling": "with replacement (a small source pool cannot fill the run "
                                      "otherwise); this is replacement AT A FIXED TRAINING BUDGET, "
                                      "not extra updates",
            "sources": self.mixture_counts(),
            "memorisation_caveat":
                "A source with few identities and many presentations can be memorised. Monitor "
                "its held-out split, not only the training loss.",
            "identity_uniqueness_basis":
                "Distinct record indexes are distinct molecular identities only as far as the "
                "source LMDB receipts state. Re-verify the Ugi Priority-1 duplicate audit and the "
                "LNPDB canonical-uniqueness receipt; this loader does not re-canonicalise SMILES.",
        }

    def mixture_summary(self):
        lines = ["CMRI_model source-weighted dataset: %d group(s) of %d molecules = %d "
                 "presentations (seed %d)" % (self.n_groups, self.group_size, self._len, self.seed)]
        for c in self.mixture_counts():
            lines.append("  %-18s target %6.3f%% | %2d shard(s) | %12d unique records | "
                         "<=%4d per group | %14d presentations (%6.3f%%) | ~%.1f per identity"
                         % (c["name"][:18], 100.0 * c["target_presentation_fraction"],
                            c["n_lmdb_shards"], c["n_unique_records"],
                            c["max_molecules_per_group"], c["planned_presentations_over_run"],
                            100.0 * c["realised_fraction_over_run"],
                            c["expected_presentations_per_identity"] or float("nan")))
        lines.append("  NOTE: these are MOLECULE PRESENTATION fractions per contrastive group, "
                     "not LUMI per-epoch data weights.")
        return "\n".join(lines)

    def write_report(self, path, split, extra=None):
        report = {}
        if os.path.isfile(path):
            try:
                with open(path, encoding="utf-8") as fh:
                    report = json.load(fh)
            except (ValueError, OSError):
                report = {}
        entry = self.exposure_report()
        entry["lmdb_shards"] = {name: [self.db_paths[i] for i in self._source_shards[si]]
                                for si, name in enumerate(self.source_names)}
        if extra:
            entry.update(extra)
        report[split] = entry
        directory = os.path.dirname(os.path.abspath(path))
        if directory:
            os.makedirs(directory, exist_ok=True)
        tmp = "%s.tmp.%d" % (path, os.getpid())
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(report, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.replace(tmp, path)
        logger.info("source mixture report: %s", path)
        return path

    def empirical_fraction(self, n_groups=None):
        """Realised source fractions over the first ``n_groups`` groups.

        Used by the unit tests and the sampler preflight to validate the
        sampler empirically rather than trusting the arithmetic.
        """
        n = self.n_groups if n_groups is None else min(int(n_groups), self.n_groups)
        totals = np.zeros(len(self.source_names), dtype=np.int64)
        for g in range(n):
            totals += np.asarray(self.group_counts(g), dtype=np.int64)
        return (totals / float(n * self.group_size)).tolist()

    # ----------------------------------------------------------------- lmdb access
    @staticmethod
    def connect_db(lmdb_path):
        return _ReadOnlyEnvLease(lmdb_path)

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_envs", None)
        state.pop("_env_pid", None)
        state["_group_cache"] = OrderedDict()
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._envs = OrderedDict()
        self._env_pid = os.getpid()
        self._group_cache = OrderedDict()

    def _own_envs(self):
        pid = os.getpid()
        if getattr(self, "_env_pid", None) != pid or getattr(self, "_envs", None) is None:
            self._envs = OrderedDict()
            self._env_pid = pid
        return self._envs

    def _get_env(self, shard_index):
        envs = self._own_envs()
        env = envs.get(shard_index)
        if env is not None:
            envs.move_to_end(shard_index)
            return env
        while len(envs) >= self.max_open_envs:
            _, old = envs.popitem(last=False)
            old.close()
            self.env_stats["evicted"] += 1
        env = self.connect_db(self.db_paths[shard_index])
        envs[shard_index] = env
        self.env_stats["opened"] += 1
        return env

    def open_env_count(self):
        envs = getattr(self, "_envs", None)
        if envs is None or getattr(self, "_env_pid", None) != os.getpid():
            return 0
        return len(envs)

    def close(self):
        envs = getattr(self, "_envs", None)
        if envs is not None and getattr(self, "_env_pid", None) == os.getpid():
            while envs:
                _, env = envs.popitem(last=False)
                env.close()
        self._envs = OrderedDict()
        self._env_pid = os.getpid()

    def __len__(self):
        return self._len

    def __getitem__(self, idx):
        # The record behind an index DEPENDS ON THE EPOCH (the offset shifts
        # the global group), so the cache key must include it. A cache keyed
        # on idx alone (as LMDBDataset's is, correctly, for a static index
        # space) would hand epoch 2 the epoch-1 molecule for any index read
        # shortly before the epoch boundary.
        return self._read_record(self._epoch_offset, int(idx))

    @lru_cache(maxsize=16)
    def _read_record(self, epoch_offset, idx):
        if epoch_offset != self._epoch_offset:          # defensive: never serve a stale epoch
            raise AssertionError("record cache asked for epoch offset %d while %d is active"
                                 % (epoch_offset, self._epoch_offset))
        _, shard_index, record_index = self.locate(idx)
        with self._get_env(shard_index).begin() as txn:
            raw = txn.get("{}".format(record_index).encode("ascii"))
        if raw is None:
            raise KeyError("%s: key b'%d' not found" % (self.db_paths[shard_index], record_index))
        record = pickle.loads(raw)
        counts = self.three_d_counts.get(shard_index)
        if counts is not None:
            n = counts[record_index]
            coordinates = record["coordinates"]
            if len(coordinates) != 10 or not 1 <= n <= 10:
                raise ValueError("Invalid 3D-prefix counts for %s key %d"
                                 % (self.db_paths[shard_index], record_index))
            record = dict(record)
            record["coordinates"] = list(coordinates[:n])
        return record


class ConcatLMDBDataset:
    """Plain, deterministic concatenation of integer-keyed LMDBs (no reweighting).

    Used for the validation splits of the CMRI_model continual arms: a
    held-out set must be a fixed, fully enumerated manifest shared by every
    arm, not a sampled mixture. Same per-process LMDB LRU / post-fork policy.
    """

    def __init__(self, lmdbs, *, name="valid", max_open_envs=DEFAULT_MAX_OPEN_ENVS,
                 three_d_counts=None, selected_ordinals=None):
        self.name = name
        self.db_paths = [os.path.abspath(p) for p in lmdbs]
        if not self.db_paths:
            raise ValueError("no LMDB given for %r" % name)
        self.sizes = []
        for path in self.db_paths:
            if not os.path.isfile(path):
                raise FileNotFoundError("%s not found" % path)
            env = SourceWeightedLMDBDataset.connect_db(path)
            try:
                with env.begin() as txn:
                    n = txn.stat()["entries"]
                    if n and txn.get(b"0") is None:
                        raise ValueError("%s: non-integer LMDB keys" % path)
            finally:
                env.close()
            self.sizes.append(n)
        self.cumulative = np.cumsum(np.asarray(self.sizes, dtype=np.int64))
        self._len = int(self.cumulative[-1]) if len(self.cumulative) else 0
        if self._len == 0:
            raise ValueError("%r is empty" % name)
        self.selected_ordinals = (None if selected_ordinals is None else
                                  _checked_ordinals(selected_ordinals, self._len))
        if self.selected_ordinals is not None:
            self._len = len(self.selected_ordinals)
        self.max_open_envs = int(max_open_envs)
        if self.max_open_envs < 1:
            raise ValueError("max_open_envs must be >= 1")
        self._envs = OrderedDict()
        self._env_pid = os.getpid()
        self.env_stats = {"opened": 0, "evicted": 0}
        self.three_d_counts = dict(three_d_counts or {})
        if self.selected_ordinals is not None:
            for shard, counts in self.three_d_counts.items():
                if len(counts) != self.sizes[shard]:
                    raise ValueError("3D prefix index length differs from physical shard count")

    connect_db = staticmethod(SourceWeightedLMDBDataset.connect_db)
    __getstate__ = SourceWeightedLMDBDataset.__getstate__
    __setstate__ = SourceWeightedLMDBDataset.__setstate__
    _own_envs = SourceWeightedLMDBDataset._own_envs
    _get_env = SourceWeightedLMDBDataset._get_env
    close = SourceWeightedLMDBDataset.close
    open_env_count = SourceWeightedLMDBDataset.open_env_count

    def __len__(self):
        return self._len

    def locate(self, idx):
        if not 0 <= int(idx) < self._len:
            raise IndexError("index %d outside 0..%d" % (idx, self._len - 1))
        ordinal = int(idx) if self.selected_ordinals is None else int(self.selected_ordinals[int(idx)])
        shard = int(np.searchsorted(self.cumulative, ordinal, side="right"))
        start = 0 if shard == 0 else int(self.cumulative[shard - 1])
        return 0, shard, ordinal - start

    @lru_cache(maxsize=16)
    def __getitem__(self, idx):
        _, shard, key = self.locate(idx)
        with self._get_env(shard).begin() as txn:
            raw = txn.get("{}".format(key).encode("ascii"))
        if raw is None:
            raise KeyError("%s: key b'%d' not found" % (self.db_paths[shard], key))
        record = pickle.loads(raw)
        counts = self.three_d_counts.get(shard)
        if counts is not None:
            n = counts[key]
            record = dict(record)
            record["coordinates"] = list(record["coordinates"][:n])
        return record

    def manifest_digest(self):
        """Stable digest of (shard path, record count) -- the held-out identity."""
        h = hashlib.sha256()
        for path, n in zip(self.db_paths, self.sizes):
            h.update(("%s:%d\n" % (os.path.basename(os.path.dirname(path)) + "/"
                                   + os.path.basename(path), n)).encode("utf-8"))
        if self.selected_ordinals is not None:
            h.update(b"\0molecule-level-validation-v2\0")
            h.update(self.selected_ordinals.astype("<i8").tobytes())
        return h.hexdigest()
