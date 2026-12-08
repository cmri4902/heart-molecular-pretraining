#!/usr/bin/env python
"""Is the reserved experimental lipid set excluded from BOTH arms' training data?

WHAT THIS IS FOR

    The downstream claim the arms exist to support is that a continually
    pretrained model predicts experimental transfection better. That claim is
    void if any of the reserved experimental lipids was seen during continual
    pretraining. The reserved set is ~1,056 identities.

    This tool answers one question and refuses to guess: for every identity in
    the reserved list, does it appear in the virtual Ugi training LMDBs or the
    LNPDB training LMDBs that the arms actually train on?

FAIL-CLOSED, AND HONEST ABOUT WHAT IT DOES NOT KNOW

    If the reserved identity list is not available, this tool exits 3 and
    reports UNRESOLVED. It does NOT exit 0, and it does NOT write a receipt
    that a later reader could mistake for a clean holdout. "We could not check"
    and "we checked and it is clean" are different states, and conflating them
    is how a leakage claim gets made by accident.

MATCHING

    Identity matching is on the canonical SMILES of the molecule, not on the
    record. One identity can occupy several records (conformer slots,
    duplicates across sources), so record counts and identity counts are
    reported separately and never summed.

    Canonicalisation uses rdkit when available (the HPC default inside
    heart_gpu). Without rdkit the tool still runs but reports its matching as
    LITERAL-ONLY and marks the result DEGRADED, because a different but valid
    SMILES spelling of a reserved molecule would be missed. A DEGRADED result
    is not a clean holdout either.

USAGE

    python tools/check_experimental_holdout.py \
        --reserved /path/to/reserved_experimental_identities.csv \
        --lipid-splits /project/yli4/ypan/lipid_library/lmdb/splits.json \
        --lnpdb-splits /project/yli4/ypan/lipid_library/lnpdb_heart/lmdb_full/splits.json \
        --json-out $EVAL/receipts/experimental_holdout.json

    # the separate structural question: arm A may be EVALUATED on held-out
    # LNPDB without LNPDB entering its training sampler
    python tools/check_experimental_holdout.py --verify-arm-a-eval

Exit codes: 0 clean | 1 LEAKAGE FOUND | 2 usage/IO error | 3 UNRESOLVED
(no reserved list, or no data to check against).

READ-ONLY. Opens LMDBs for reading, writes only the JSON receipt it is asked
for, and never modifies a dataset, a manifest or a checkpoint.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime, timezone

EXIT_CLEAN, EXIT_LEAK, EXIT_ERROR, EXIT_UNRESOLVED = 0, 1, 2, 3
SMILES_FIELDS = ("smiles", "smi", "canonical_smiles", "SMILES", "Smiles")
ID_FIELDS = ("id", "identity", "lipid_id", "name", "compound_id")


def canonicaliser():
    """(function, mode). rdkit when present; literal fallback otherwise."""
    try:
        from rdkit import Chem, RDLogger

        RDLogger.DisableLog("rdApp.*")

        def canon(smi):
            if not smi:
                return None
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                return None
            return Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)

        return canon, "rdkit-canonical"
    except Exception:
        def canon(smi):
            return smi.strip() if smi else None

        return canon, "literal-only"


def read_reserved(path, canon):
    """The reserved identities: CSV with a SMILES column, or one per line."""
    rows, skipped = [], 0
    with open(path, newline="", encoding="utf-8-sig") as fh:
        head = fh.read(4096)
        fh.seek(0)
        if "," in head or "\t" in head:
            dialect = csv.Sniffer().sniff(head) if "," in head else csv.excel_tab
            reader = csv.DictReader(fh, dialect=dialect)
            field = next((f for f in (reader.fieldnames or []) if f in SMILES_FIELDS), None)
            if field is None:
                raise SystemExit(
                    "%s: no SMILES column found (looked for %s); columns are %s"
                    % (path, list(SMILES_FIELDS), reader.fieldnames))
            idfield = next((f for f in (reader.fieldnames or []) if f in ID_FIELDS), None)
            for rec in reader:
                smi = (rec.get(field) or "").strip()
                c = canon(smi)
                if c is None:
                    skipped += 1
                    continue
                rows.append((c, smi, (rec.get(idfield) or "").strip() if idfield else ""))
        else:
            # One SMILES per line. A single-column CSV still has a header row,
            # and treating "smiles" as a molecule would silently inflate the
            # reserved count by one and compare a non-molecule against the
            # datasets.
            for lineno, line in enumerate(fh):
                smi = line.strip()
                if not smi or smi.startswith("#"):
                    continue
                if lineno == 0 and smi.lower() in {f.lower() for f in SMILES_FIELDS} | {
                        "id", "identity", "name", "compound", "compound_id"}:
                    continue
                c = canon(smi)
                if c is None:
                    skipped += 1
                    continue
                rows.append((c, smi, ""))
    return rows, skipped


def lmdb_paths(splits_json, split="train"):
    with open(splits_json, encoding="utf-8") as fh:
        payload = json.load(fh)
    entries = payload.get(split) or payload.get("splits", {}).get(split) or []
    if isinstance(entries, dict):
        entries = entries.get("lmdb") or entries.get("files") or []
    base = os.path.dirname(os.path.abspath(splits_json))
    out = []
    for e in entries:
        p = e if isinstance(e, str) else (e.get("path") or e.get("lmdb"))
        if not p:
            continue
        out.append(p if os.path.isabs(p) else os.path.join(base, p))
    return out


def iter_smiles(paths, canon, limit=None):
    """Canonical SMILES of every record in these LMDBs, with record counts."""
    import pickle

    import lmdb

    n_records = 0
    for path in paths:
        if not os.path.exists(path):
            raise SystemExit("LMDB not found: %s" % path)
        env = lmdb.open(path, readonly=True, lock=False, readahead=False, meminit=False,
                        subdir=os.path.isdir(path))
        try:
            with env.begin(write=False) as txn:
                for _key, value in txn.cursor():
                    n_records += 1
                    if limit and n_records > limit:
                        return
                    try:
                        rec = pickle.loads(value)
                    except Exception:
                        continue
                    smi = None
                    if isinstance(rec, dict):
                        for f in SMILES_FIELDS:
                            if rec.get(f):
                                smi = rec[f]
                                break
                    if smi is None:
                        continue
                    c = canon(smi)
                    if c is not None:
                        yield c, n_records
        finally:
            env.close()


def scan(paths, reserved_set, canon, limit=None):
    """-> (hits, n_records, n_identities)."""
    hits = {}
    seen = set()
    last = 0
    for c, n in iter_smiles(paths, canon, limit=limit):
        last = n
        seen.add(c)
        if c in reserved_set:
            hits[c] = hits.get(c, 0) + 1
    return hits, last, len(seen)


def verify_arm_a_eval():
    """Arm A can be EVALUATED on held-out LNPDB without LNPDB entering its
    training sampler. Checked structurally, in the source, because it is the
    thing most likely to be got wrong by a later edit."""
    here = os.path.dirname(os.path.abspath(__file__))
    model_root = os.path.dirname(os.path.dirname(here))
    task = os.path.join(model_root, "unimol", "tasks",
                        "unimol_contrastive_lipid_sources.py")
    notes, problems = [], []
    src = open(task, encoding="utf-8").read()
    # training presentations come only from the source-weighted sampler
    if "_build_train_source" not in src or "_build_valid_source" not in src:
        problems.append("the task no longer separates train and valid source construction")
    def method_body(name):
        """One method's source, bounded by the NEXT method at the same
        indentation. Slicing to end-of-file would drag in every later method
        and give a false positive."""
        start = src.index("def %s" % name)
        indent = src.rfind("\n", 0, start) + 1
        prefix = src[indent:start]            # the leading whitespace
        nxt = src.find("\n%sdef " % prefix, start)
        return src[start:nxt if nxt != -1 else len(src)]

    train_part = method_body("_build_train_source")
    valid_part = method_body("_build_valid_source")
    if "SourceWeightedLMDBDataset" not in train_part:
        problems.append("the training split is not built from SourceWeightedLMDBDataset")
    if "SourceWeightedLMDBDataset" in valid_part:
        problems.append("a validation split is built from the source-weighted SAMPLER; "
                        "held-out data must be a fixed enumerated manifest")
    if "ConcatLMDBDataset" not in valid_part:
        problems.append("the validation splits are not fixed concatenations")
    notes.append("train split  -> SourceWeightedLMDBDataset (presentation schedule)")
    notes.append("valid splits -> ConcatLMDBDataset (fixed, fully enumerated manifests)")
    notes.append("so a LNPDB *evaluation* manifest cannot reach the training sampler:")
    notes.append("  evaluating arm A on held-out LNPDB leaves its training mix unchanged")
    notes.append("  (virtual Ugi + General replay, LNPDB presentation fraction 0.0)")
    notes.append("arm A training contract: --lnpdb-presentation-fraction 0.0")
    notes.append("NOTE: both arms replay General data, so the General checkpoint's own")
    notes.append("      training set is a pretraining source here too -- audit experimental")
    notes.append("      holdout overlap against it as well, not only against the lipid sets.")
    return notes, problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reserved", default=None,
                    help="CSV or one-per-line file of the reserved experimental identities")
    ap.add_argument("--lipid-splits", default=None, help="virtual Ugi splits.json")
    ap.add_argument("--lnpdb-splits", default=None, help="LNPDB splits.json")
    ap.add_argument("--general-data", default=None,
                    help="directory holding the general train.lmdb. BOTH arms replay General "
                         "data, so this is a pretraining source and overlap with the "
                         "experimental holdout must be audited here too.")
    ap.add_argument("--split", default="train",
                    help="which split to scan (default train: the leakage question)")
    ap.add_argument("--limit", type=int, default=None,
                    help="stop after N records per source (smoke testing only; a limited "
                         "scan can never establish a clean holdout and is marked DEGRADED)")
    ap.add_argument("--expect-identities", type=int, default=1056,
                    help="expected size of the reserved set; a mismatch is reported")
    ap.add_argument("--verify-arm-a-eval", action="store_true",
                    help="only check that arm A can be evaluated on held-out LNPDB without "
                         "LNPDB entering its training sampler")
    ap.add_argument("--json-out", default=None)
    ns = ap.parse_args(argv)

    print("=" * 78)
    print(" CMRI_model — reserved experimental holdout check")
    print("=" * 78)

    if ns.verify_arm_a_eval:
        notes, problems = verify_arm_a_eval()
        for n in notes:
            print(" %s" % n)
        for p in problems:
            print(" FAIL  %s" % p, file=sys.stderr)
        print("=" * 78)
        print(" RESULT: %s" % ("FAIL" if problems else
                               "arm A evaluation on held-out LNPDB does not touch its "
                               "training sampler"))
        return EXIT_LEAK if problems else EXIT_CLEAN

    canon, mode = canonicaliser()
    print(" identity matching : %s" % mode)
    degraded = []
    if mode == "literal-only":
        degraded.append("rdkit is unavailable: SMILES were compared literally, so a different "
                        "valid spelling of a reserved molecule would NOT be detected")
    if ns.limit:
        degraded.append("--limit %d: only part of each source was scanned" % ns.limit)

    # ---- the reserved list is the thing most likely to be missing ----
    if not ns.reserved:
        print(" reserved list     : NOT PROVIDED")
        print("=" * 78)
        print(" RESULT: UNRESOLVED — the reserved experimental identity list was not supplied.")
        print()
        print(" This is NOT a clean holdout and must not be reported as one. Until the data")
        print(" owner provides the ~%d reserved identities, this delivery cannot claim a" % ns.expect_identities)
        print(" leakage-free experimental holdout, and no transfection-prediction result")
        print(" derived from these checkpoints is defensible.")
        print("=" * 78)
        if ns.json_out:
            write_receipt(ns.json_out, {"status": "UNRESOLVED", "reason": "no reserved list",
                                        "matching": mode, "degraded": degraded})
        return EXIT_UNRESOLVED
    if not os.path.isfile(ns.reserved):
        print(" reserved list     : %s NOT FOUND" % ns.reserved, file=sys.stderr)
        return EXIT_ERROR

    reserved, skipped = read_reserved(ns.reserved, canon)
    reserved_set = {c for c, _s, _i in reserved}
    print(" reserved list     : %s" % ns.reserved)
    print(" reserved records  : %d  (unparseable: %d)" % (len(reserved), skipped))
    print(" reserved identities: %d distinct canonical SMILES" % len(reserved_set))
    if len(reserved_set) != ns.expect_identities:
        print(" NOTE: expected %d reserved identities, found %d — confirm the list is the "
              "right one before relying on this check"
              % (ns.expect_identities, len(reserved_set)))

    sources = []
    if ns.lipid_splits:
        sources.append(("virtual Ugi", ns.lipid_splits))
    if ns.lnpdb_splits:
        sources.append(("LNPDB", ns.lnpdb_splits))
    general_paths = []
    if ns.general_data:
        general_paths = [os.path.join(ns.general_data, "train.lmdb")]
    elif ns.lipid_splits or ns.lnpdb_splits:
        print()
        print(" WARNING: --general-data was not given. Both arms REPLAY General data, so the")
        print(" General training set is a pretraining source. Without it this audit covers")
        print(" only the lipid sources and CANNOT establish an inductive experimental holdout.")
        degraded.append("the General replay source was not audited (--general-data missing)")
    if not sources and not general_paths:
        print(" RESULT: UNRESOLVED — no --lipid-splits/--lnpdb-splits to scan", file=sys.stderr)
        return EXIT_UNRESOLVED

    findings = {}
    leaked = False
    if general_paths:
        hits, n_records, n_identities = scan(general_paths, reserved_set, canon, ns.limit)
        findings["General (replayed by BOTH arms)"] = {
            "lmdbs": len(general_paths), "records_scanned": n_records,
            "distinct_identities": n_identities,
            "reserved_identities_present": len(hits),
            "reserved_records_present": sum(hits.values()),
            "examples": sorted(hits)[:20],
            "status": "LEAKAGE" if hits else "clean",
        }
        print()
        print(" General (replayed by BOTH arms, %d LMDB(s))" % len(general_paths))
        print("   records scanned        %d" % n_records)
        print("   distinct identities    %d" % n_identities)
        print("   reserved identities in it  %d" % len(hits))
        if hits:
            leaked = True
            for c in sorted(hits)[:10]:
                print("     LEAK  %s  (%d record(s))" % (c, hits[c]))
    for label, splits in sources:
        paths = lmdb_paths(splits, ns.split)
        if not paths:
            print(" %-12s : no '%s' entries in %s" % (label, ns.split, splits))
            findings[label] = {"status": "UNRESOLVED", "reason": "no split entries"}
            continue
        hits, n_records, n_identities = scan(paths, reserved_set, canon, ns.limit)
        findings[label] = {
            "splits_json": splits, "split": ns.split, "lmdbs": len(paths),
            "records_scanned": n_records, "distinct_identities": n_identities,
            "reserved_identities_present": len(hits),
            "reserved_records_present": sum(hits.values()),
            "examples": sorted(hits)[:20],
            "status": "LEAKAGE" if hits else "clean",
        }
        print()
        print(" %s (%s split, %d LMDB(s))" % (label, ns.split, len(paths)))
        print("   records scanned        %d" % n_records)
        print("   distinct identities    %d" % n_identities)
        print("   reserved identities in it  %d" % len(hits))
        print("   reserved records in it     %d" % sum(hits.values()))
        if hits:
            leaked = True
            for c in sorted(hits)[:10]:
                print("     LEAK  %s  (%d record(s))" % (c, hits[c]))

    print()
    print("=" * 78)
    if leaked:
        print(" RESULT: LEAKAGE FOUND — reserved experimental identities are present in the")
        print(" continual training data. The experimental holdout is NOT clean and no")
        print(" transfection claim may be made from these arms until the data is rebuilt.")
        status = "LEAKAGE"
    elif degraded:
        print(" RESULT: DEGRADED — no reserved identity was found, but the check was weakened:")
        for d in degraded:
            print("   * %s" % d)
        print(" This does NOT establish a leakage-free holdout. Re-run inside heart_gpu")
        print(" (rdkit present) over the full datasets.")
        status = "DEGRADED"
    else:
        print(" RESULT: clean — no reserved experimental identity appears in either arm's")
        print(" continual training data, matched on canonical SMILES.")
        status = "clean"
    print("=" * 78)

    if ns.json_out:
        write_receipt(ns.json_out, {"status": status, "matching": mode,
                                    "degraded": degraded,
                                    "reserved_identities": len(reserved_set),
                                    "expected_identities": ns.expect_identities,
                                    "sources": findings})
    return EXIT_LEAK if leaked else (EXIT_UNRESOLVED if degraded else EXIT_CLEAN)


def write_receipt(path, payload):
    payload = dict(payload)
    payload["generated_utc"] = datetime.now(timezone.utc).isoformat()
    payload["tool"] = os.path.basename(__file__)
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.write("\n")
    print(" receipt: %s" % path)


if __name__ == "__main__":
    sys.exit(main())
