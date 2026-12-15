#!/usr/bin/env python3
"""Evaluation-only in-house library. Reuses HEART's conformers.py; no labels exported."""
import argparse
import csv
import hashlib
import json
import os
import pickle
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path('/project/yli4/ypan/lipid_library')
DEFAULT_EXCEL = ROOT / 'input/inhouse_lipids_1056_log2.xlsx'
DEFAULT_OUT = ROOT / 'inhouse_representation_v1'
SEEDS = (1, 2, 3)
BATCH = 448
POLICY = dict(target_3d=10, min_3d=6, initial_attempts=15, retry_attempts=50,
              initial_seed=0, retry_seed=15, max_iterations=4000, max_atoms=400)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def atomic_bytes(p, b):
    tmp = p.with_name(p.name + '.tmp')
    tmp.write_bytes(b)
    os.replace(tmp, p)


def write_json(p, obj):
    atomic_bytes(p, (json.dumps(obj, indent=2, sort_keys=True)+'\n').encode())


def write_csv(p, rows, fields):
    with p.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader(); w.writerows(rows)


def candidates(excel):
    from openpyxl import load_workbook
    from rdkit import Chem
    wb = load_workbook(excel, read_only=True, data_only=True)
    groups, mapping, invalid = {}, [], []
    try:
        sheets = []
        for ws in wb:
            header = next(ws.values, ())
            if 'SMILES' in header and 'Code' in header:
                sheets.append((ws, header))
        if len(sheets) != 1:
            raise ValueError('Expected exactly one sheet with Code and SMILES columns')
        ws, header = sheets[0]
        ci, si = header.index('Code'), header.index('SMILES')
        ai = header.index('Anhydride') if 'Anhydride' in header else None
        for rn, row in enumerate(ws.iter_rows(min_row=2, values_only=True), 2):
            if not any(v is not None for v in row):
                continue
            code, smi = row[ci], row[si]
            mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
            if mol is None:
                invalid.append({'row':rn, 'code':str(code), 'reason':'invalid_primary_SMILES'})
                continue
            iso = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
            conn = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
            mid = hashlib.sha256(conn.encode()).hexdigest()
            n = Chem.AddHs(mol).GetNumAtoms()
            item = dict(molecule_id=mid, code=str(code), smiles=iso, connectivity=conn,
                        anhydride=str(row[ai]) if ai is not None else '',
                        source_row=rn, heavy_atoms=mol.GetNumHeavyAtoms(), total_atoms=n)
            # Deterministic representative: first original spreadsheet row.
            groups.setdefault(conn, item)
            mapping.append(dict(item, representative_code=groups[conn]['code']))
    finally:
        wb.close()
    if invalid:
        raise ValueError(f'{len(invalid)} invalid primary SMILES; first row(s): {invalid[:5]}')
    return list(groups.values()), mapping


def generate(item):
    """Only store actual successful 3D coordinates. Runtime adds the usual 2D view."""
    import numpy as np
    from rdkit import Chem
    from conformers import smi2coords_pretrain, smi2_3Dcoords, n_distinct
    smi = item['smiles']
    if item['total_atoms'] > POLICY['max_atoms']:
        return dict(item, status='excluded', reason='over400', n_3d=0, n_distinct=0), None
    try:
        rec, stats = smi2coords_pretrain(smi, n_3d=10, store_2d=False,
                                        max_try=15, max_iteration=4000,
                                        max_atoms_for_3d=400, seed_start=0)
        coords = list(rec['coordinates'][:stats['n_3d_success']])
        initial = len(coords)
        retry = 0
        if initial < POLICY['min_3d']:
            extra, retry_stats = smi2_3Dcoords(smi, cnt=10-initial, max_try=50,
                                                max_iteration=4000, seed_start=15)
            coords.extend(extra)
            retry = retry_stats['attempts']
        expected = [a.GetSymbol() for a in Chem.AddHs(Chem.MolFromSmiles(smi)).GetAtoms()]
        if rec['atoms'] != expected or len(expected) != item['total_atoms']:
            raise RuntimeError('atom identity mismatch')
        if any(c.shape != (len(expected),3) or c.dtype != np.float32 or not np.isfinite(c).all() for c in coords):
            raise RuntimeError('invalid coordinates')
        n = len(coords)
        distinct = int(n_distinct(coords))
        qc = dict(item, n_3d=n, n_distinct=distinct, initial_3d=initial,
                  retry_attempts=retry, status='accepted' if n >= 6 else 'excluded',
                  reason='' if n >= 6 else 'insufficient_real_3d')
        return qc, dict(smi=smi, atoms=expected, coordinates=coords) if n >= 6 else None
    except Exception as e:
        return dict(item, status='error', reason=f'{type(e).__name__}: {e}', n_3d=0, n_distinct=0), None


def write_lmdb(path, ordered, cache):
    import lmdb
    env = lmdb.open(str(path), subdir=False, map_size=2*1024**3, lock=True)
    try:
        with env.begin(write=True) as txn:
            for i, row in enumerate(ordered):
                qc, rec = pickle.loads((cache / (row['molecule_id']+'.pkl')).read_bytes())
                if qc['status'] != 'accepted' or rec is None or qc['molecule_id'] != row['molecule_id']:
                    raise RuntimeError('Invalid cached record')
                if not txn.put(str(i).encode(), pickle.dumps(rec, protocol=4), overwrite=False):
                    raise RuntimeError('duplicate LMDB key')
        env.sync()
        with env.begin() as txn:
            if txn.stat()['entries'] != len(ordered):
                raise RuntimeError('LMDB count mismatch')
            for i, row in enumerate(ordered):
                rec = pickle.loads(txn.get(str(i).encode()))
                if rec['smi'] != row['smiles'] or len(rec['coordinates']) != row['n_3d']:
                    raise RuntimeError('LMDB record verification mismatch')
    finally:
        env.close()
    lock = Path(str(path)+'-lock')
    if lock.exists(): lock.unlink()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--excel', type=Path, default=DEFAULT_EXCEL)
    ap.add_argument('--out', type=Path, default=DEFAULT_OUT)
    ap.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK','4')))
    cli = ap.parse_args()
    import numpy as np
    import rdkit
    import lmdb  # fail early before expensive chemistry
    import conformers
    excel, out = cli.excel.resolve(strict=True), cli.out.resolve()
    if cli.workers < 1: ap.error('workers must be positive')
    if out.exists(): raise FileExistsError(f'Completed output already exists: {out}')
    cand, mapping = candidates(excel)
    if len(mapping) != 1056 or len(cand) != 880:
        raise ValueError(f'Unexpected workbook counts: {len(mapping)} primary, {len(cand)} connectivity groups (expected 1056/880)')
    partial = out.with_name(out.name+'.partial')
    partial.mkdir(parents=True, exist_ok=True)
    # Single writer; kernel releases lock on job termination.
    import fcntl
    with (partial/'build.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if out.exists(): raise FileExistsError(out)
        identity = dict(excel_sha256=sha(excel), rdkit_version=rdkit.__version__,
                        numpy_version=np.__version__, policy=POLICY,
                        generator_sha256=sha(Path(conformers.__file__)),
                        builder_sha256=sha(Path(__file__)), primary_count=len(mapping),
                        candidate_count=len(cand), sampling_seeds=list(SEEDS), batch_size=BATCH)
        ip = partial/'build_identity.json'
        if ip.exists() and json.loads(ip.read_text()) != identity:
            raise RuntimeError('Partial build fingerprint differs; choose a new output path')
        write_json(ip, identity)
        cache = partial/'record_cache'; cache.mkdir(exist_ok=True)
        missing = [r for r in cand if not (cache/(r['molecule_id']+'.pkl')).exists()]
        print(f'Candidates {len(cand)}; already cached {len(cand)-len(missing)}; generating {len(missing)}', flush=True)
        with ProcessPoolExecutor(max_workers=cli.workers) as pool:
            futures = {pool.submit(generate, r):r for r in missing}
            for i, future in enumerate(as_completed(futures), 1):
                r = futures[future]
                qc, rec = future.result()
                atomic_bytes(cache/(r['molecule_id']+'.pkl'), pickle.dumps((qc,rec),protocol=4))
                if i % 10 == 0 or i == len(missing): print(f'Generated {i}/{len(missing)}',flush=True)
        qc = [pickle.loads((cache/(r['molecule_id']+'.pkl')).read_bytes())[0] for r in cand]
        fields = list(cand[0]) + ['n_3d','n_distinct','initial_3d','retry_attempts','status','reason']
        write_csv(partial/'quality.csv',qc,fields)
        write_csv(partial/'connectivity_mapping.csv',mapping,list(mapping[0]))
        accepted = [r for r in qc if r['status']=='accepted']
        if any(r['status']=='error' for r in qc):
            raise RuntimeError('Unexpected generation errors: inspect quality.csv; do not silently exclude')
        if len(accepted)<BATCH: raise RuntimeError('Fewer than 448 QC-eligible molecules')
        # Recreate only derived outputs after interruption; expensive record cache stays intact.
        derived = partial/'library'
        if derived.exists(): shutil.rmtree(derived)
        derived.mkdir()
        write_lmdb(derived/'master.lmdb',accepted,cache)
        write_csv(derived/'master_records.csv',[dict(r,key=i) for i,r in enumerate(accepted)],['key']+fields)
        sample_meta = {}
        for seed in SEEDS:
            d = derived/f'seed{seed}'; d.mkdir()
            ids = np.random.default_rng(seed).choice(len(accepted), BATCH, replace=False).tolist()
            selected = [accepted[i] for i in ids]
            write_lmdb(d/'valid.lmdb',selected,cache)
            write_csv(d/'records.csv',[dict(r,key=j,master_key=k) for j,(r,k) in enumerate(zip(selected,ids))],['key','master_key']+fields)
            # Compatibility with the existing validation reader; never a training source.
            write_json(d/'splits.json',dict(complete=True,smoke=False,kind='inhouse_evaluation_only',train=[],valid=['valid.lmdb'],n_valid=BATCH,seed=seed))
            sample_meta[str(seed)] = dict(records=BATCH, lmdb_sha256=sha(d/'valid.lmdb'),records_sha256=sha(d/'records.csv'),splits_sha256=sha(d/'splits.json'))
        write_json(partial/'manifest.json',dict(**identity,complete=True,accepted=len(accepted),excluded=len(qc)-len(accepted),
                   actual_real_3d=sum(r['n_3d'] for r in accepted),master_lmdb_sha256=sha(derived/'master.lmdb'),
                   coordinate_policy='store only real 3D prefix; existing loader appends runtime 2D',samples=sample_meta,
                   note='QC-conditioned population; no independent pretraining overlap claim'))
        partial.rename(out)
        print(f'COMPLETE: {out}; {len(accepted)}/{len(cand)} QC-eligible',flush=True)

if __name__=='__main__': main()
