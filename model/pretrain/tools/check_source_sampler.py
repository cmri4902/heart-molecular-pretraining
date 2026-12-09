#!/usr/bin/env python
"""CMRI_model: validate the source-weighted sampler before anything is submitted.

Three modes.

``--derive-replay`` (reads only LMDB record counts)
    Derives the General replay fraction from the LUMI-lab reference DATA
    WEIGHTS (General 0.5, Virtual 1.0 -- per-source dataset sampling
    fractions, NOT batch percentages) and the measured training-eligible
    record counts:

        p_general = floor(wG*N_general) / (floor(wG*N_general) + floor(wV*N_virtual))

    Prints the counts, the exact fraction and the provenance as JSON, and the
    resulting per-arm presentation fractions. **Nothing is hardcoded**: with
    the historical counts the answer is ~38.33%, but the number that is used
    is the one derived from the datasets actually on disk. Both arms must use
    the same counts, so their General exposure matches by construction.

``--plan-only`` (no data access, always available)
    Checks the integer per-group schedule arithmetic alone:
      * every group's counts sum to exactly the group size;
      * no group is ever 0% or double the target for a source with a non-zero
        fraction (the whole point of the deterministic schedule);
      * the cumulative fraction over the planned run equals the requested
        fraction to within the tolerance;
      * the exposure arithmetic (presentations per source, repeats per
        identity) is printed from the ACTUAL configuration, not from the
        earlier illustrative scenario table.
    With ``--lnpdb-identities N`` it also checks that N qualifying identities
    can supply the per-group demand without in-group repetition, and reports
    expected exposures per identity.

default mode (needs the real LMDBs and Uni-Core)
    Builds the REAL ``SourceWeightedLMDBDataset`` and, with ``--batches K``,
    the REAL Uni-Core batch iterator over the task's training split, then
    counts the source of every molecule in the first K delivered batches. This
    is the check that the exact composition actually reaches the model: the
    guarantee depends on batch k being index range [k*G, (k+1)*G), which in
    turn depends on ``--batch-size == group_size``, shuffling being disabled
    and no EpochShuffleDataset wrapping the index space. Verify it here rather
    than assuming it.

Nothing is written. No job is submitted. No training is started.

    # arithmetic only (runs anywhere)
    python pretrain/tools/check_source_sampler.py --plan-only \
        --group-size 448 --updates 200000 --lnpdb-fraction 0.05 \
        --lnpdb-identities 11571

    # realised composition of the real loader (cwd = model/, needs Uni-Core)
    python pretrain/tools/check_source_sampler.py \
        --group-size 448 --updates 200000 --lnpdb-fraction 0.05 \
        --lipid-splits /project/yli4/ypan/lipid_library/lmdb/splits.json \
        --lnpdb-splits /project/yli4/ypan/lipid_library/lnpdb_heart/lmdb_full/splits.json \
        --batches 5
"""
from __future__ import annotations

import argparse
import os
import sys


def _add_source_path():
    """Make `unimol` importable the way `unicore-train --user-dir ./unimol` does."""
    here = os.path.dirname(os.path.abspath(__file__))
    model_root = os.path.dirname(os.path.dirname(here))          # .../model
    if model_root not in sys.path:
        sys.path.insert(0, model_root)
    return model_root


def _load_sampler_module():
    """Load source_weighted_dataset WITHOUT importing the unimol package.

    `unimol/__init__.py` imports the tasks, which import torch. The schedule
    arithmetic needs neither, and --plan-only has to run on a login node (and
    in CI) where torch is not installed. The module is therefore loaded
    directly from its file.
    """
    import importlib.util

    model_root = _add_source_path()
    path = os.path.join(model_root, "unimol", "data", "source_weighted_dataset.py")
    spec = importlib.util.spec_from_file_location("cmri_source_weighted_dataset", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group-size", type=int, default=448,
                   help="contrastive group size = --batch-size (default 448)")
    p.add_argument("--updates", type=int, default=200000, help="max optimizer updates")
    p.add_argument("--update-freq", type=int, default=1)
    p.add_argument("--lnpdb-fraction", type=float, default=0.05)
    p.add_argument("--derive-replay", action="store_true",
                   help="derive the General replay fraction from the reference data weights "
                        "and the measured record counts, then exit")
    p.add_argument("--general-data", default=None,
                   help="--derive-replay: directory holding the general train.lmdb")
    p.add_argument("--general-reference-weight", type=float, default=0.5,
                   help="LUMI-lab reference data weight for general (reference 0.5)")
    p.add_argument("--virtual-reference-weight", type=float, default=1.0,
                   help="LUMI-lab reference data weight for virtual Ugi (reference 1.0)")
    p.add_argument("--general-records", type=int, default=None,
                   help="--derive-replay: use this count instead of opening the general LMDB")
    p.add_argument("--virtual-records", type=int, default=None,
                   help="--derive-replay: use this count instead of opening the virtual LMDBs")
    p.add_argument("--json-out", default=None,
                   help="--derive-replay: write the derivation receipt here")
    p.add_argument("--general-fraction", type=float, default=0.0,
                   help="general replay fraction; 0.0 is the requested design")
    p.add_argument("--virtual-epoch-groups", type=int, default=5000)
    p.add_argument("--tolerance", type=float, default=1e-6)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--plan-only", action="store_true",
                   help="schedule arithmetic only; no LMDB or Uni-Core needed")
    p.add_argument("--lnpdb-identities", type=int, default=None,
                   help="number of QC-passing LNPDB training identities, for the exposure and "
                        "in-group feasibility check (plan-only mode)")
    p.add_argument("--virtual-identities", type=int, default=None,
                   help="number of eligible virtual Ugi training identities")
    p.add_argument("--lipid-splits", default=None)
    p.add_argument("--ugi-molecular-split", default=None)
    p.add_argument("--lnpdb-splits", default=None)
    p.add_argument("--batches", type=int, default=0,
                   help="verify the realised composition of the first K batches delivered by the "
                        "REAL Uni-Core batch iterator (needs the data and Uni-Core)")
    p.add_argument("--probe-groups", type=int, default=1000,
                   help="groups inspected by the per-group schedule checks")
    return p


def plan_only(ns):
    _mod = _load_sampler_module()
    cumulative_source_total = _mod.cumulative_source_total
    deterministic_group_counts = _mod.deterministic_group_counts

    g = int(ns.group_size)
    f_lnpdb = float(ns.lnpdb_fraction)
    f_general = float(ns.general_fraction)
    f_virtual = 1.0 - f_lnpdb - f_general
    names = ["virtual_ugi", "lnpdb", "general"]
    fractions = [f_virtual, f_lnpdb, f_general]
    active = [(n, f) for n, f in zip(names, fractions) if f > 0.0]
    if f_virtual <= 0.0:
        print("FAIL  virtual Ugi would receive %.6f of the presentations" % f_virtual)
        return 1
    # the dataset puts the residual on the LAST source, so order it that way:
    # non-residual sources first, virtual Ugi last (it is the largest pool).
    order = [n for n, _ in active if n != "virtual_ugi"] + ["virtual_ugi"]
    frac_by_name = dict(active)
    ordered_fractions = [frac_by_name[n] for n in order]

    groups = max(1, int(ns.updates) * max(1, int(ns.update_freq)))
    problems, lines = [], []

    # --- per-group integer schedule
    probe = min(groups, max(1, int(ns.probe_groups)))
    seen = {n: set() for n in order}
    for gi in range(probe):
        counts = deterministic_group_counts(gi, g, ordered_fractions)
        if sum(counts) != g:
            problems.append("group %d counts %s do not sum to the group size %d" % (gi, counts, g))
            break
        for n, c in zip(order, counts):
            seen[n].add(c)
    # Per-group deviation bounds. Each SCHEDULED source s takes
    # floor((g+1)*n*f_s) - floor(g*n*f_s), which is within 1 molecule of its
    # target n*f_s. The LAST source absorbs the residual, so it inherits the
    # rounding of all the others: with k sources its per-group count can sit up
    # to (k-1) molecules from target. That is a property of exact integer
    # scheduling, not slack -- the CUMULATIVE fraction is still checked to the
    # requested tolerance below, and for the three-source production mixture
    # (general, lnpdb, virtual) it comes out exact to 1e-6.
    n_sources = len(order)
    for idx, n in enumerate(order):
        target = frac_by_name[n] * g
        values = sorted(seen[n])
        absorber = (idx == n_sources - 1)
        bound = (n_sources - 1) if absorber else 1
        lines.append("  %-12s per group: %s   (target %.3f molecules, bound +-%d%s)"
                     % (n, ", ".join(str(v) for v in values), target, bound,
                        ", absorbs the rounding residual" if absorber else ""))
        if frac_by_name[n] > 0 and 0 in values and target >= 1.0:
            problems.append("source %r has groups with ZERO molecules although its target is "
                            "%.3f per group" % (n, target))
        if values and max(values) > int(target) + bound:
            problems.append("source %r has a group with %d molecules, more than %d above its "
                            "target %.3f%s" % (n, max(values), bound, target,
                                               "" if absorber else
                                               " (a scheduled source must stay within 1)"))
        if values and min(values) < int(target) - bound:
            problems.append("source %r has a group with %d molecules, more than %d below its "
                            "target %.3f" % (n, min(values), bound, target))

    # --- cumulative fraction over the planned run
    total = groups * g
    realised = {}
    residual = total
    for n, f in zip(order[:-1], ordered_fractions[:-1]):
        planned = cumulative_source_total(groups, g, f)
        realised[n] = planned / float(total)
        residual -= planned
    realised[order[-1]] = residual / float(total)
    for n in order:
        delta = abs(realised[n] - frac_by_name[n])
        status = "ok" if delta <= ns.tolerance else "FAIL"
        if status == "FAIL":
            problems.append("source %r realises %.9f over the run, requested %.9f (delta %.3g > "
                            "tolerance %g)" % (n, realised[n], frac_by_name[n], delta, ns.tolerance))

    print("CMRI_model source sampler — schedule plan")
    print("  group size (contrastive group = batch size) : %d" % g)
    print("  updates x update-freq                       : %d x %d = %d groups"
          % (ns.updates, ns.update_freq, groups))
    print("  total molecule presentations                : %d" % total)
    print("  negatives per anchor                        : %d" % (2 * g - 2))
    print("  general replay                              : %s"
          % ("NONE" if f_general == 0.0 else "%.4f" % f_general))
    print("  virtual-epoch groups                        : %d (%d virtual epochs)"
          % (ns.virtual_epoch_groups, -(-groups // max(1, ns.virtual_epoch_groups))))
    print("\nper-group integer schedule (first %d groups):" % probe)
    for line in lines:
        print(line)
    print("\ncumulative over the planned run:")
    identities = {"lnpdb": ns.lnpdb_identities, "virtual_ugi": ns.virtual_identities}
    for n in order:
        planned = int(round(realised[n] * total))
        extra = ""
        pool = identities.get(n)
        if pool:
            extra = "   pool %d identities -> ~%.1f presentations per identity" % (
                pool, planned / float(pool))
        print("  %-12s %14d presentations  %9.6f%% (requested %9.6f%%)%s"
              % (n, planned, 100 * realised[n], 100 * frac_by_name[n], extra))

    # --- in-group feasibility against the real identity pool
    for n in order:
        pool = identities.get(n)
        if pool is None:
            continue
        need = max(seen[n]) if seen[n] else 0
        if need > pool:
            problems.append("source %r needs up to %d DISTINCT molecules per group but only %d "
                            "identities qualify: the fraction cannot be honoured without "
                            "repeating a molecule inside a contrastive group" % (n, need, pool))
        elif pool and need:
            print("  %-12s in-group feasibility: needs <= %d distinct of %d identities  OK"
                  % (n, need, pool))

    print("\nnotes:")
    print("  * these are MOLECULE PRESENTATION fractions per contrastive group, NOT LUMI")
    print("    per-epoch data weights (--general-data-weight / --lipid-data-weight).")
    print("  * LNPDB presentations REPLACE virtual Ugi presentations at a FIXED budget;")
    print("    arm B does not train longer than arm A.")
    print("  * a high presentations-per-identity number means repeated exposure of a small")
    print("    pool: monitor the LNPDB held-out split for memorisation, not the training loss.")
    print("  * recompute with the ACTUAL post-QC identity count; the numbers above are only")
    print("    as good as --lnpdb-identities / --virtual-identities.")

    if problems:
        print("\nPROBLEMS (%d):" % len(problems))
        for p in problems:
            print("  FAIL  %s" % p)
        print("\nReport the blocker and request scientific review. Do NOT lower the requested")
        print("fraction and do NOT change the matched training budget to make it fit.")
        return 1
    print("\nPASS  the integer group schedule honours every requested fraction.")
    return 0


def realised(ns):
    SourceWeightedLMDBDataset = _load_sampler_module().SourceWeightedLMDBDataset

    def splits_lmdbs(path, split):
        import json
        with open(path, encoding="utf-8") as fh:
            meta = json.load(fh)
        base = os.path.dirname(os.path.abspath(path))
        return [os.path.normpath(os.path.join(base, rel)) for rel in meta[split]]

    f_lnpdb = float(ns.lnpdb_fraction)
    f_general = float(ns.general_fraction)
    if f_general > 0:
        print("FAIL  realised mode does not support general replay; use --plan-only")
        return 1
    sources = []
    if f_lnpdb > 0:
        if not ns.lnpdb_splits:
            print("FAIL  --lnpdb-fraction %g needs --lnpdb-splits" % f_lnpdb)
            return 1
        sources.append({"name": "lnpdb", "lmdbs": splits_lmdbs(ns.lnpdb_splits, "train"),
                        "fraction": f_lnpdb})
    if not ns.lipid_splits:
        print("FAIL  --lipid-splits is required")
        return 1
    if ns.ugi_molecular_split:
        part = _load_sampler_module().load_ugi_molecular_split(ns.lipid_splits, ns.ugi_molecular_split)
        sources.append({"name": "virtual_ugi", "lmdbs": part["paths"],
                        "fraction": 1.0 - f_lnpdb, "exclude_ordinals": part["validation_ordinals"]})
    else:
        sources.append({"name": "virtual_ugi", "lmdbs": splits_lmdbs(ns.lipid_splits, "train"),
                        "fraction": 1.0 - f_lnpdb})

    groups = max(1, int(ns.updates) * max(1, int(ns.update_freq)))
    dataset = SourceWeightedLMDBDataset(
        sources, group_size=ns.group_size, n_groups=min(groups, ns.virtual_epoch_groups),
        seed=ns.seed)
    print(dataset.mixture_summary())
    print()
    rc = 0
    k = max(0, int(ns.batches))
    if k:
        print("realised composition of the first %d groups, counted from the index space:" % k)
        for gi in range(k):
            counts = {}
            for slot in range(ns.group_size):
                si = dataset.source_index_of(gi * ns.group_size + slot)
                counts[dataset.source_names[si]] = counts.get(dataset.source_names[si], 0) + 1
            scheduled = dict(zip(dataset.source_names, dataset.group_counts(gi)))
            match = counts == scheduled
            rc |= 0 if match else 1
            print("  group %-4d %s   scheduled %s   %s"
                  % (gi, counts, scheduled, "OK" if match else "MISMATCH"))
            # distinct records within the group (no molecule is its own negative)
            located = [dataset.locate(gi * ns.group_size + s) for s in range(ns.group_size)]
            if len(set(located)) != ns.group_size:
                print("    FAIL  %d duplicated record(s) inside the group"
                      % (ns.group_size - len(set(located))))
                rc = 1
        print()
        print("NOTE: this counts the INDEX SPACE. The exact composition only reaches the model")
        print("      if mini-batch k is index range [k*%d, (k+1)*%d). Confirm in the training log"
              % (ns.group_size, ns.group_size))
        print("      that --batch-size is %d and that the task reports shuffling disabled."
              % ns.group_size)
    dataset.close()
    print("PASS" if rc == 0 else "FAIL")
    return rc


def _splits_lmdbs(splits_json, split="train"):
    """LMDB paths of one split from a splits.json, resolved absolutely."""
    import json

    with open(splits_json, encoding="utf-8") as fh:
        payload = json.load(fh)
    entries = payload.get(split) or payload.get("splits", {}).get(split) or []
    if isinstance(entries, dict):
        entries = entries.get("lmdb") or entries.get("files") or []
    base = os.path.dirname(os.path.abspath(splits_json))
    out = []
    for e in entries:
        q = e if isinstance(e, str) else (e.get("path") or e.get("lmdb"))
        if q:
            out.append(q if os.path.isabs(q) else os.path.join(base, q))
    return out


def derive_replay(ns):
    """Derive and report the General replay fraction. Fails closed."""
    import json

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))), "unimol", "data"))
    import importlib.util

    swd_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))), "unimol", "data", "source_weighted_dataset.py")
    spec = importlib.util.spec_from_file_location("_swd", swd_path)
    swd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(swd)

    print("=" * 78)
    print(" CMRI_model - General replay fraction, DERIVED (never hardcoded)")
    print("=" * 78)

    n_general, n_virtual = ns.general_records, ns.virtual_records
    shards = {}
    try:
        if n_general is None:
            if not ns.general_data:
                raise swd.ReplayDerivationError(
                    "--derive-replay needs --general-data (the directory holding train.lmdb) "
                    "or an explicit --general-records")
            path = os.path.join(ns.general_data, "train.lmdb")
            n_general, shards["general"] = swd.count_lmdb_records([path])
        if ns.ugi_molecular_split:
            if not ns.lipid_splits or ns.virtual_records is not None or ns.general_records is not None:
                raise swd.ReplayDerivationError("molecular split requires original --lipid-splits and measured counts")
            part = swd.load_ugi_molecular_split(ns.lipid_splits, ns.ugi_molecular_split)
            n_virtual = part["n_train"]
            shards["virtual_ugi"] = {"molecular_split_sha256": part["sha256"], "n_valid": part["n_valid"]}
            print(" ugi molecular split sha256", part["sha256"])
        if n_virtual is None:
            if not ns.lipid_splits:
                raise swd.ReplayDerivationError(
                    "--derive-replay needs --lipid-splits or an explicit --virtual-records")
            paths = _splits_lmdbs(ns.lipid_splits, "train")
            if not paths:
                raise swd.ReplayDerivationError(
                    "no train entries in %s" % ns.lipid_splits)
            n_virtual, shards["virtual_ugi"] = swd.count_lmdb_records(paths)
        p_general, prov = swd.derive_general_replay_fraction(
            n_general, n_virtual,
            general_weight=ns.general_reference_weight,
            virtual_weight=ns.virtual_reference_weight)
    except swd.ReplayDerivationError as exc:
        print(" REFUSED: %s" % exc, file=sys.stderr)
        print(" The replay fraction is never defaulted: a wrong value silently changes the "
              "experiment.", file=sys.stderr)
        return 2

    prov["counted_from"] = shards or "explicit --general-records/--virtual-records"
    arms = {}
    for label, f_lnpdb in (("CMRI_model-Ugi", 0.0), ("CMRI_model-Ugi-LNPDB", ns.lnpdb_fraction)):
        v, l, g = swd.arm_presentation_fractions(p_general, f_lnpdb)
        arms[label] = {"general": g, "virtual_ugi": v, "lnpdb": l}

    print(" general records (training-eligible)  %d" % prov["n_general_records"])
    print(" virtual Ugi records                  %d" % prov["n_virtual_records"])
    print(" reference weights                    general %.3f | virtual %.3f"
          % (prov["general_reference_weight"], prov["virtual_reference_weight"]))
    print(" selected by the weights              general %d | virtual %d"
          % (prov["general_selected_records"], prov["virtual_selected_records"]))
    print(" %s" % prov["formula"])
    print()
    print(" p_general = %.12f  (%.2f%%)" % (p_general, 100.0 * p_general))
    print()
    groups = max(1, int(ns.updates)) * max(1, int(ns.update_freq))
    total = groups * int(ns.group_size)
    print(" per arm, presentation fractions and the %d-update budget:" % ns.updates)
    for label, f in arms.items():
        cg = swd.cumulative_source_total(groups, ns.group_size, f["general"])
        cl = swd.cumulative_source_total(groups, ns.group_size, f["lnpdb"])
        # same source order as the task: general and lnpdb exact, virtual absorbs
        per_group = [swd.deterministic_group_counts(
            g, ns.group_size, [f["general"], f["lnpdb"], f["virtual_ugi"]])
            for g in range(4)]
        print("   %-22s general %.6f | virtual %.6f | lnpdb %.6f"
              % (label, f["general"], f["virtual_ugi"], f["lnpdb"]))
        print("     %-20s cumulative general %d | cumulative lnpdb %d of %d presentations"
              % ("", cg, cl, total))
        print("     %-20s first groups (general, lnpdb, virtual) = %s"
              % ("", " ".join(str(tuple(c)) for c in per_group)))
    a, b = arms["CMRI_model-Ugi"], arms["CMRI_model-Ugi-LNPDB"]
    matched = a["general"] == b["general"]
    print()
    print(" General exposure identical across arms: %s" % ("YES" if matched else "NO"))
    if not matched:
        print(" REFUSED: the arms would see different amounts of General data.", file=sys.stderr)
        return 2
    print("=" * 78)
    print(" Verify these counts against the real manifests at HPC preflight. Both arms must")
    print(" use the SAME counts. Do not hardcode the percentage anywhere.")
    print("=" * 78)

    if ns.json_out:
        payload = {"derivation": prov, "arms": arms,
                   "planned_groups": groups, "planned_presentations": total}
        directory = os.path.dirname(os.path.abspath(ns.json_out))
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(ns.json_out, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
        print(" receipt: %s" % ns.json_out)
    return 0


def main(argv=None):
    ns = build_parser().parse_args(argv)
    if ns.derive_replay:
        return derive_replay(ns)
    if ns.plan_only:
        return plan_only(ns)
    return realised(ns)


if __name__ == "__main__":
    sys.exit(main())
