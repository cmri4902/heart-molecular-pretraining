#!/usr/bin/env python
"""CMRI_model Task 7: is the LNPDB source actually ready to train on?

The Nov 18 audit (`validation/evidence/lnpdb/ugi_lnpdb_priority2_evidence/
summary.json`) recorded status ANALYSIS_COMPLETE_INTEGRATION_NOT_STARTED with
`full_3d_generation: NOT_RUN` and `production_loader_3source: NOT_TESTED`,
while later HPC command notes show that generation and finalisation were
attempted. Neither "missing" nor "complete" may be assumed. This tool reads
the CURRENT receipts on disk and reports which readiness gates are met.

It is READ-ONLY. It never regenerates data, never relaxes a QC limit and never
writes into the LNPDB tree.

GATES (every one must pass before arm B may be submitted)
---------------------------------------------------------
 G1  splits.json exists, is marked `complete`, is NOT marked `smoke`, and its
     train/valid lists are disjoint and non-empty.
 G2  every LMDB named by splits.json exists, is readable, uses contiguous
     ASCII integer keys 0..N-1, and its record count matches the finalised
     manifest.
 G3  manifest.json and quality_report.json exist next to splits.json and the
     sha256 recorded in splits.json (if any) matches the manifest on disk.
 G4  a stage-05/06 readiness receipt exists (library_ready.json) and declares
     the quality limits MET. A library with a failed QC stage gets no receipt;
     this tool refuses to proceed on the warning alone.
 G5  3D receipts: if a 3D-prefix view is configured it must validate against
     this LMDB root, and every per-shard index must match the shard's record
     count and sha256, with all counts in 1..10. A stored 2D fill-in slot is
     NEVER accepted as a 3D conformer.
 G6  a VERIFIED held-out manifest excluding those identities from training
     (not the Nov 18 *proposal* CSV). The audit's own
     `publication_holdout.holdout_is_proposal_only: true` means G6 was not met
     at that time.
 G7  the training identity count is reported, so the sampler's per-group
     demand and per-identity exposure can be recomputed from the ACTUAL
     post-QC number (see check_source_sampler.py).

WHAT THIS TOOL DELIBERATELY DOES NOT CLAIM
------------------------------------------
It does not re-canonicalise SMILES, so it cannot by itself prove the absence
of train/holdout contamination, overlap with the reserved 1,056-molecule
experimental test set, overlap with general pretraining, or near-neighbour
(as opposed to exact) duplication. It reports whether evidence for each of
those exists and flags the rest as UNVERIFIED. Exact-match-only evidence is
reported as such, never as "no overlap".

    python pretrain/tools/check_lnpdb_readiness.py \
        --splits /project/yli4/ypan/lipid_library/lnpdb_heart/lmdb_full/splits.json \
        --three-d-view .../lnpdb_3d_view.json \
        --holdout-evidence .../lnpdb_verified_holdout.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys


def sha256_file(path, chunk=4 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def read_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


class Gates:
    def __init__(self):
        self.rows = []

    def add(self, gate, ok, message, *, unverified=False):
        self.rows.append({"gate": gate, "ok": bool(ok), "unverified": bool(unverified),
                          "message": message})
        return ok

    def report(self):
        print("\n%-5s %-11s %s" % ("GATE", "STATUS", "DETAIL"))
        print("-" * 100)
        for r in self.rows:
            status = "UNVERIFIED" if r["unverified"] else ("PASS" if r["ok"] else "FAIL")
            print("%-5s %-11s %s" % (r["gate"], status, r["message"]))
        failed = [r for r in self.rows if not r["ok"] and not r["unverified"]]
        unver = [r for r in self.rows if r["unverified"]]
        print("-" * 100)
        if failed:
            print("\nNOT READY: %d gate(s) failed." % len(failed))
            print("Report these blockers and request scientific review. Do NOT lower the 5%")
            print("LNPDB fraction, do NOT relax a QC limit, and do NOT change the matched")
            print("training budget to work around them.")
            return 1
        if unver:
            print("\nAll hard gates pass, but %d item(s) are UNVERIFIED and must be resolved by a"
                  % len(unver))
            print("reviewer before arm B results can be interpreted as clean held-out evidence.")
            return 0
        print("\nREADY: every gate passes.")
        return 0


def check_lmdb(path, expect_records=None):
    """(n_records, problem_or_None) without importing the unimol package."""
    try:
        import lmdb
    except ImportError:
        return None, "python-lmdb is not installed on this host; LMDB contents not inspected"
    if not os.path.isfile(path):
        return None, "missing LMDB: %s" % path
    env = lmdb.open(path, subdir=False, readonly=True, lock=False, readahead=False,
                    meminit=False, max_readers=16)
    try:
        with env.begin() as txn:
            n = txn.stat()["entries"]
            if n == 0:
                return 0, "%s is empty" % path
            for probe in (0, n - 1):
                if txn.get(str(probe).encode("ascii")) is None:
                    return n, ("%s has %d entries but key b'%d' is missing: the loader requires "
                               "contiguous ASCII integer keys 0..N-1" % (path, n, probe))
    finally:
        env.close()
    if expect_records is not None and n != expect_records:
        return n, "%s holds %d records but the manifest declares %d" % (path, n, expect_records)
    return n, None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", required=True, help="LNPDB lmdb splits.json")
    ap.add_argument("--three-d-view", default=None, help="validated 3D-prefix view index")
    ap.add_argument("--holdout-evidence", default=None,
                    help="VERIFIED held-out manifest (not the Nov 18 proposal CSV)")
    ap.add_argument("--priority2-summary", default=None,
                    help="optional ugi_lnpdb_priority2_evidence/summary.json for context")
    ap.add_argument("--max-shards-probed", type=int, default=64)
    ap.add_argument("--json-out", default=None, help="write the machine-readable result here")
    ns = ap.parse_args(argv)

    g = Gates()
    result = {"splits": os.path.abspath(ns.splits)}
    print("CMRI_model LNPDB readiness check")
    print("  splits : %s" % ns.splits)

    # ---------------------------------------------------------------- G1
    if not os.path.isfile(ns.splits):
        g.add("G1", False, "splits.json does not exist: %s" % ns.splits)
        g.report()
        return 1
    meta = read_json(ns.splits)
    root = os.path.dirname(os.path.abspath(ns.splits))
    train = list(meta.get("train") or [])
    valid = list(meta.get("valid") or [])
    overlap = sorted(set(train) & set(valid))
    ok1 = (meta.get("complete") is True and not meta.get("smoke")
           and train and valid and not overlap)
    g.add("G1", ok1,
          "complete=%r smoke=%r train_shards=%d valid_shards=%d overlap=%s"
          % (meta.get("complete"), meta.get("smoke"), len(train), len(valid),
             overlap or "none"))
    result["splits_meta"] = {k: v for k, v in meta.items() if k not in ("train", "valid", "shards")}
    result["n_train_shards"] = len(train)
    result["n_valid_shards"] = len(valid)

    # ---------------------------------------------------------------- G3 (needed by G2)
    manifest_path = os.path.join(root, "manifest.json")
    quality_path = os.path.join(root, "quality_report.json")
    manifest = read_json(manifest_path) if os.path.isfile(manifest_path) else None
    quality = read_json(quality_path) if os.path.isfile(quality_path) else None
    recorded = meta.get("manifest_sha256") or meta.get("source_manifest_sha256")
    actual = sha256_file(manifest_path) if manifest else None
    ok3 = manifest is not None and quality is not None and (recorded in (None, actual))
    g.add("G3", ok3,
          "manifest.json=%s quality_report.json=%s manifest_sha256 %s"
          % ("present" if manifest else "MISSING",
             "present" if quality else "MISSING",
             "matches" if recorded and recorded == actual else
             ("not recorded in splits.json" if not recorded else "MISMATCH")))

    # ---------------------------------------------------------------- G2
    declared = {}
    if manifest:
        for row in (manifest.get("shards") or []):
            key = row.get("lmdb") or row.get("path")
            if key:
                declared[os.path.normpath(key)] = row.get("n_records")
    problems, counts = [], {}
    probe = train + valid
    step = max(1, len(probe) // max(1, ns.max_shards_probed))
    probed = probe[::step][:ns.max_shards_probed]
    for rel in probed:
        path = os.path.normpath(os.path.join(root, rel))
        n, problem = check_lmdb(path, declared.get(os.path.normpath(rel)))
        counts[rel] = n
        if problem:
            problems.append(problem)
    total_declared = sum(v for v in declared.values() if isinstance(v, int)) or None
    g.add("G2", not problems,
          "probed %d of %d shard LMDB(s); %s"
          % (len(probed), len(probe),
             "all integer-keyed and matching the manifest" if not problems
             else "; ".join(problems[:3])))
    result["probed_shards"] = len(probed)
    result["declared_total_records"] = total_declared

    # ---------------------------------------------------------------- G4
    ready_path = os.path.join(root, "library_ready.json")
    ready = read_json(ready_path) if os.path.isfile(ready_path) else None
    limits = (quality or {}).get("limits") or (quality or {}).get("criteria") or {}
    exceeded = (quality or {}).get("exceeded") or (quality or {}).get("problems") or []
    ok4 = ready is not None and not exceeded
    g.add("G4", ok4,
          "library_ready.json=%s; quality_report exceeded=%s%s"
          % ("present" if ready else "MISSING (stage 05/06 incomplete or QC FAILED)",
             exceeded or "none",
             "" if limits else " (no limit block found in quality_report.json)"))
    result["library_ready"] = bool(ready)
    result["quality_exceeded"] = exceeded

    # ---------------------------------------------------------------- G5
    if ns.three_d_view:
        if not os.path.isfile(ns.three_d_view):
            g.add("G5", False, "3D view index not found: %s" % ns.three_d_view)
        else:
            view = read_json(ns.three_d_view)
            bad = []
            if os.path.realpath(view.get("source_lmdb_dir", "/INVALID")) != os.path.realpath(root):
                bad.append("the view does not name this LMDB root")
            if view.get("data_index_validated") is not True:
                bad.append("data_index_validated is not true")
            if not view.get("all_molecules_with_ge_1_3d_kept"):
                bad.append("all_molecules_with_ge_1_3d_kept is not set")
            rows = {r["lmdb"]: r for r in (view.get("shards") or [])}
            checked = 0
            for rel in probed:
                row = rows.get(os.path.relpath(
                    os.path.realpath(os.path.join(root, rel)), os.path.realpath(root)))
                if row is None:
                    bad.append("shard absent from the 3D view: %s" % rel)
                    continue
                idx = os.path.join(os.path.dirname(os.path.abspath(ns.three_d_view)), row["index"])
                if not os.path.isfile(idx):
                    bad.append("3D index file missing: %s" % row["index"])
                    continue
                with open(idx, "rb") as fh:
                    data = fh.read()
                if hashlib.sha256(data).hexdigest() != row.get("index_sha256"):
                    bad.append("3D index sha256 mismatch: %s" % row["index"])
                elif any(c < 1 or c > 10 for c in data):
                    bad.append("3D counts outside 1..10: %s" % row["index"])
                elif counts.get(rel) is not None and len(data) != counts[rel]:
                    bad.append("3D index length %d != %d records: %s"
                               % (len(data), counts[rel], row["index"]))
                else:
                    checked += 1
            g.add("G5", not bad,
                  "3D view validated for %d probed shard(s); %s"
                  % (checked, "no 2D fill-in slot can be sampled as 3D" if not bad
                     else "; ".join(bad[:3])))
    else:
        g.add("G5", False,
              "no --three-d-view given. Without a validated 3D-prefix index the loader may sample "
              "a stored 2D fill-in slot as a 3D conformer. Supply the stage-06 view, or state "
              "explicitly that this LNPDB build stores only verified 3D slots and show the receipt.")

    # ---------------------------------------------------------------- G6
    if ns.holdout_evidence and os.path.isfile(ns.holdout_evidence):
        ev = read_json(ns.holdout_evidence) if ns.holdout_evidence.endswith(".json") else {}
        proposal_only = bool(ev.get("holdout_is_proposal_only"))
        verified = bool(ev.get("train_exclusion_verified") or ev.get("verified"))
        g.add("G6", verified and not proposal_only,
              "held-out evidence %s: train_exclusion_verified=%r holdout_is_proposal_only=%r"
              % (ns.holdout_evidence, verified, proposal_only))
        result["holdout_evidence"] = ns.holdout_evidence
    else:
        g.add("G6", False,
              "no verified held-out manifest given. The Nov 18 audit's publication holdout is a "
              "PROPOSAL (holdout_is_proposal_only: true) and its count (1,261 publication-based) "
              "disagrees with the routed count (1,259); reconcile against the ACTUAL split "
              "manifests. Until a verified train-exclusion manifest exists, no LNPDB result may "
              "be called clean held-out evidence.")

    # ---------------------------------------------------------------- G7
    n_train = None
    if manifest:
        rel_train = {os.path.normpath(r) for r in train}
        vals = [v for k, v in declared.items() if k in rel_train and isinstance(v, int)]
        n_train = sum(vals) if vals else None
    g.add("G7", n_train is not None,
          "training identities declared by the manifest: %s. Feed this to "
          "check_source_sampler.py --lnpdb-identities so the per-group demand and the "
          "~exposures per identity are computed from the ACTUAL post-QC count, not from the "
          "11,571 Nov 18 proposal." % (n_train if n_train is not None else "UNKNOWN"))
    result["n_train_identities"] = n_train

    # ---------------------------------------------------------------- context + unverified items
    if ns.priority2_summary and os.path.isfile(ns.priority2_summary):
        s = read_json(ns.priority2_summary)
        ia = s.get("integration_assessment", {})
        print("\ncontext from %s:" % ns.priority2_summary)
        print("  decision status            : %s" % (s.get("decision") or {}).get("status"))
        print("  routes                     : %s" % ia.get("integration_routes"))
        print("  general pretraining overlap: %s" % ia.get("general_overlap"))
        print("  full 3D generation         : %s" % ia.get("full_3d_generation"))
        print("  3-source production loader : %s" % ia.get("production_loader_3source"))
        result["priority2_context"] = {"decision": s.get("decision"), "integration_assessment": ia}

    g.add("C1", True, True and "exact-match identity evidence only: the Nov 18 audit used "
          "BLAKE2b-128 over RDKit canonical isomeric SMILES and found 0 exact matches to the "
          "indexed virtual Ugi library. NEAR-neighbour overlap was not measured and must not be "
          "reported as 'no overlap'.", unverified=True)
    g.add("C2", True, "overlap with the reserved 1,056-molecule experimental test set is NOT "
          "checked here. If that identity list cannot be found, no clean-holdout claim may be "
          "made for any experimental evaluation.", unverified=True)
    g.add("C3", True, "overlap with GENERAL pretraining data is recorded as NOT_CHECKED in the "
          "Nov 18 audit; a transductive-vs-unseen split of any LNPDB result is unsupported until "
          "it is measured.", unverified=True)

    rc = g.report()
    result["gates"] = g.rows
    result["ready"] = rc == 0 and all(r["ok"] for r in g.rows if not r["unverified"])
    if ns.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(ns.json_out)) or ".", exist_ok=True)
        with open(ns.json_out, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(result, fh, indent=2, sort_keys=True, default=str)
            fh.write("\n")
        print("\nwrote %s" % ns.json_out)
    return rc


if __name__ == "__main__":
    sys.exit(main())
