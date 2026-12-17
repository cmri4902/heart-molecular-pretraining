#!/usr/bin/env python3
"""Prepare the HEART in-house reaction benchmark locally.

Run from any working directory in heart_gpu:
    python /path/to/model/finetune/prepare_benchmark_dataset.py
    python /path/to/model/finetune/prepare_benchmark_dataset.py --check-only

Default: validate all source records, then create a NEW output directory.
No conformer regeneration, checkpoint loading, training, or network calls.
The source directory is never modified. Existing output is never overwritten.

Fixed 80/20 sample holdout, unstratified five-fold CV inside development.
Output LMDBs use numeric ASCII keys and pickled molecular dictionaries.
This is an explicit new storage contract; a reaction-aware dataset adapter
must consume sample_index.csv and product_index.csv, group by sample_id,
and aggregate product predictions BEFORE computing one loss per sample.
Do not pass these molecular records to an unmodified single-molecule trainer.
"""

import argparse
import hashlib
import csv
import json
import math
import pickle
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold, train_test_split

PROJECT = Path('/project/yli4/ypan')
DEFAULT_SOURCE = PROJECT / 'lipid_library/inhouse_finetune_v2'
DEFAULT_OUT = PROJECT / 'lipid_library/inhouse_benchmark_v2'
DEFAULT_REPO = Path(__file__).resolve().parents[2]
N_FOLDS = 5
N_CONFORMERS = 10
ALPHA = 0.5
EXPECTED_SAMPLES = 1056
EXPECTED_STRUCTURES = 1452
EXPECTED_COUNTS = {1: 660, 2: 396}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path, required):
    with path.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames is not None, f'Empty CSV: {path}')
        missing = set(required) - set(reader.fieldnames)
        require(not missing, f'{path.name}: missing columns {sorted(missing)}')
        return list(reader)


def index_unique(rows, key):
    result = {}
    for row in rows:
        value = row[key].strip()
        require(value and value not in result, f'Empty or duplicate {key}: {value!r}')
        result[value] = row
    return result


def number(value, label):
    try:
        x = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f'Invalid numeric value: {label}') from exc
    require(math.isfinite(x), f'Nonfinite value: {label}')
    return x


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-8)


def record_path(source, value):
    require(bool(value.strip()), 'Empty record_path')
    p = Path(value).expanduser()
    if not p.is_absolute():
        p = source / p
        if not p.exists() and Path(value).name == value:
            p = source / 'records' / value
    p = p.resolve()
    require(p.is_relative_to((source / 'records').resolve()),
            f'Record is outside source records directory: {p}')
    require(p.is_file() and p.suffix == '.npz' and not p.name.endswith('.tmp.npz'),
            f'Missing or invalid NPZ: {p}')
    return p


def load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        require({'atoms', 'coordinates'} <= set(data.files), f'Missing NPZ arrays: {path.name}')
        atoms = data['atoms']
        coords = data['coordinates']
        metadata = data['metadata'].item() if 'metadata' in data.files else ''
    require(atoms.ndim == 1 and len(atoms) > 0 and atoms.dtype.kind in 'US',
            f'Invalid atoms: {path.name}')
    require(all(str(a).strip() for a in atoms), f'Empty atom token: {path.name}')
    require(coords.shape == (N_CONFORMERS, len(atoms), 3),
            f'Unexpected coordinates shape {coords.shape}: {path.name}')
    require(coords.dtype.kind == 'f' and np.isfinite(coords).all(),
            f'Invalid coordinates: {path.name}')
    return atoms, coords.astype(np.float32, copy=False), metadata


def load_source(source):
    samples = index_unique(read_csv(source / 'samples.csv',
        ['sample_id', 'anhydride', 'alcohol', 'aldehyde', 'target_log2']), 'sample_id')
    structures = index_unique(read_csv(source / 'structures.csv',
        ['structure_id', 'smiles', 'n_valid_3d', 'record_path']), 'structure_id')
    mapping = read_csv(source / 'sample_products.csv', ['sample_id', 'role', 'structure_id'])
    products = read_csv(source / 'all_products.csv',
        ['sample_id', 'role', 'structure_id', 'product_loss_weight',
         'target_log2', 'n_valid_3d', 'record_path'])

    require(len(samples) == EXPECTED_SAMPLES, f'Expected {EXPECTED_SAMPLES} samples, got {len(samples)}')
    require(len(structures) == EXPECTED_STRUCTURES, 'Unexpected number of structures')
    require(len(products) == EXPECTED_STRUCTURES and len(mapping) == len(products),
            'Unexpected number of product mappings')
    def triplet(row):
        return tuple(row[k].strip() for k in ('sample_id', 'role', 'structure_id'))
    require(Counter(map(triplet, mapping)) == Counter(map(triplet, products)),
            'sample_products.csv and all_products.csv disagree')
    groups = defaultdict(list)
    for row in products:
        sid, role, mid = triplet(row)
        require(sid in samples and mid in structures, 'Unknown sample or structure ID')
        require(role in {'primary', 'secondary'}, f'Unknown product role: {role}')
        require(close(number(row['target_log2'], sid), number(samples[sid]['target_log2'], sid)),
                f'Target mismatch for {sid}')
        require(number(row['n_valid_3d'], mid) == N_CONFORMERS, f'Invalid conformer count: {mid}')
        groups[sid].append(dict(row, sample_id=sid, role=role, structure_id=mid))

    require(set(groups) == set(samples), 'Some samples have no mapped product')
    require(dict(Counter(map(len, groups.values()))) == EXPECTED_COUNTS,
            'Unexpected single/dual-product distribution')
    owners = defaultdict(set)
    from rdkit import Chem
    smiles_owners = defaultdict(set)
    for sid, rows in groups.items():
        rows.sort(key=lambda r: r['role'] != 'primary')
        require([r['role'] for r in rows] == (['primary'] if len(rows) == 1 else ['primary', 'secondary']),
                f'Invalid product roles for {sid}')
        expected_weight = 1.0 if len(rows) == 1 else ALPHA
        for row in rows:
            mid = row['structure_id']
            owners[mid].add(sid)
            smi = structures[mid]['smiles'].strip()
            require(bool(smi), f'Empty SMILES: {mid}')
            mol = Chem.MolFromSmiles(smi)
            require(mol is not None, f'Invalid SMILES: {mid}')
            smiles_owners[Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)].add(sid)
            require(close(number(row['product_loss_weight'], mid), expected_weight), f'Unexpected weight: {mid}')
            require(record_path(source, row['record_path']) == record_path(source, structures[mid]['record_path']),
                    f'Conflicting record_path: {mid}')
        require(len({r['structure_id'] for r in rows}) == len(rows), f'Duplicate product in {sid}')
    require(set(owners) == set(structures), 'Unreferenced structure IDs')
    require(all(len(v) == 1 for v in owners.values()),
            'Structure ID shared across samples; group-based splitting required')
    require(all(len(v) == 1 for v in smiles_owners.values()),
            'Identical canonical SMILES shared across samples; group-based splitting required')

    paths = {}
    for mid, row in structures.items():
        require(number(row['n_valid_3d'], mid) == N_CONFORMERS, f'Invalid conformer count: {mid}')
        p = record_path(source, row['record_path'])
        load_npz(p)  # validate every record, not just a single example
        paths[mid] = p
    require(len(set(paths.values())) == len(structures), 'Multiple structure IDs reference the same NPZ')
    actual = {p.resolve() for p in (source / 'records').rglob('*.npz') if not p.name.endswith('.tmp.npz')}
    require(actual == set(paths.values()), 'NPZ inventory does not match structures.csv')
    return samples, structures, groups, paths


def make_splits(samples, seed, test_fraction):
    ids = np.array(sorted(samples))
    dev, test = train_test_split(ids, test_size=test_fraction, random_state=seed, shuffle=True)
    dev, test = np.sort(dev), np.sort(test)
    require(not (set(dev) & set(test)) and set(dev) | set(test) == set(ids), 'Invalid holdout')
    folds = []
    val_counter = Counter()
    for fold, (tr, va) in enumerate(KFold(n_splits=N_FOLDS, shuffle=True, random_state=seed).split(dev), 1):
        parts = {'train': set(dev[tr]), 'validation': set(dev[va])}
        require(not parts['train'] & parts['validation'], 'Fold overlap')
        require(set.union(*parts.values()) == set(dev), 'Incomplete fold')
        val_counter.update(parts['validation'])
        folds.append(parts)
        print(f'Fold {fold}: train={len(tr)}, validation={len(va)}')
    require(set(val_counter) == set(dev) and set(val_counter.values()) == {1}, 'Each development sample must validate exactly once')
    print(f'Development={len(dev)}, independent test={len(test)}')
    for name, members in [('development', dev), ('test', test)]:
        print(name, 'anhydride:', dict(Counter(samples[sid]['anhydride'] for sid in members)))
        values = np.array([float(samples[sid]['target_log2']) for sid in members])
        print(name, 'target quantiles:', np.quantile(values, [0, .25, .5, .75, 1]).tolist())
    return folds, dev, test


def write_csv(path, fields, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build_output(root, source, repo, samples, structures, groups, paths, folds, dev, test, args):
    import lmdb  # Only needed when actually writing output.
    (root / 'shards').mkdir()
    (root / 'splits').mkdir()
    sample_rows, product_rows, shard_info = [], [], []
    ids = sorted(samples)
    for shard_id, offset in enumerate(range(0, len(ids), args.samples_per_shard)):
        shard_ids = ids[offset:offset + args.samples_per_shard]
        shard_name = f'shards/shard_{shard_id:05d}.lmdb'
        shard_path = root / shard_name
        env = lmdb.open(str(shard_path), subdir=False, map_size=1024**3,
                        readonly=False, create=True, max_dbs=1)
        key_index = 0
        try:
            with env.begin(write=True) as txn:
                for sid in shard_ids:
                    sample = samples[sid]
                    rows = groups[sid]
                    target = number(sample['target_log2'], sid)
                    entry = {'sample_id': sid, 'target_log2': target,
                             'anhydride': sample['anhydride'], 'alcohol': sample['alcohol'],
                             'aldehyde': sample['aldehyde'], 'n_products': len(rows),
                             'smiles_1': '', 'smiles_2': '', 'structure_id_1': '', 'structure_id_2': '',
                             'weight_1': 1.0 if len(rows) == 1 else ALPHA,
                             'weight_2': 0.0 if len(rows) == 1 else ALPHA}
                    for product_num, row in enumerate(rows, 1):
                        mid = row['structure_id']
                        atoms, coords, metadata = load_npz(paths[mid])
                        smi = structures[mid]['smiles']
                        weight = number(row['product_loss_weight'], mid)
                        key = str(key_index)
                        # Keep each product as an independent molecular geometry.
                        # target belongs to the reaction, NEVER an individual-product measurement.
                        record = {'atoms': atoms.tolist(), 'coordinates': list(coords),
                                  'smi': smi, 'smiles': smi, 'target': [target],
                                  'target_log2': target, 'sample_id': sid, 'structure_id': mid,
                                  'role': row['role'], 'product_weight': weight,
                                  'product_loss_weight': weight, 'n_valid_3d': N_CONFORMERS,
                                  'metadata': metadata, 'target_scope': 'reaction'}
                        require(txn.put(key.encode('ascii'), pickle.dumps(record, protocol=4), overwrite=False),
                                f'Duplicate LMDB key {key}')
                        product_rows.append({'sample_id': sid, 'structure_id': mid, 'role': row['role'],
                                             'smiles': smi, 'product_weight': weight,
                                             'target_log2': target, 'n_valid_3d': N_CONFORMERS,
                                             'shard': shard_name, 'key': key})
                        entry[f'smiles_{product_num}'] = smi
                        entry[f'structure_id_{product_num}'] = mid
                        key_index += 1
                    sample_rows.append(entry)
            env.sync()
            with env.begin() as txn:
                require(txn.stat()['entries'] == key_index, 'LMDB record count mismatch')
                # Verify persisted records and index keys, including the final record.
                for i in range(key_index):
                    value = txn.get(str(i).encode('ascii'))
                    require(value is not None, f'Missing persisted LMDB key {i}')
                    item = pickle.loads(value)  # trusted, self-written local data only
                    require(len(item['coordinates']) == N_CONFORMERS, 'Persisted conformer count mismatch')
        finally:
            env.close()
        shard_info.append({'path': shard_name, 'samples': len(shard_ids), 'products': key_index})
        print(f'Written {shard_name}: {len(shard_ids)} samples, {key_index} products')

    require(len(sample_rows) == len(samples) and len(product_rows) == len(structures), 'Output row count mismatch')
    write_csv(root / 'sample_index.csv', list(sample_rows[0]), sample_rows)
    write_csv(root / 'product_index.csv', list(product_rows[0]), product_rows)
    for name, members in [('train_ids', dev), ('test_ids', test)]:
        write_csv(root / 'splits' / f'{name}.csv', ['sample_id'], [{'sample_id': sid} for sid in members])
    for i, parts in enumerate(folds, 1):
        rows = [{'sample_id': sid, 'split': split} for split, members in parts.items() for sid in sorted(members)]
        write_csv(root / 'splits' / f'fold_{i:02d}.csv', ['sample_id', 'split'], rows)
    manifest = {
        'dataset': 'inhouse_benchmark_v2', 'source': str(source), 'repository': str(repo),
        'sample_count': len(samples), 'structure_count': len(structures),
        'conformer_count': len(structures) * N_CONFORMERS, 'conformers_per_structure': N_CONFORMERS,
        'alpha': ALPHA, 'target': 'target_log2', 'target_scope': 'reaction',
        'seed': args.seed, 'folds': N_FOLDS, 'split_unit': 'sample_id', 'stratification': None,
        'test_fraction': args.test_fraction, 'development_count': len(dev), 'test_count': len(test),
        'test_ids': 'splits/test_ids.csv', 'development_ids': 'splits/train_ids.csv',
        'cv_scope': 'development_only',
        'fold_counts': [{k: len(v) for k, v in f.items()} for f in folds],
        'shard_format': 'single-file LMDB, zero-based ASCII keys, Python pickle protocol 4',
        'sample_index': 'sample_index.csv', 'product_index': 'product_index.csv',
        'splits': [f'splits/fold_{i:02d}.csv' for i in range(1, N_FOLDS + 1)],
        'shards': shard_info,
        'split_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root / 'splits').glob('*.csv'))},
        'training_contract': 'Group all products of each sample in one batch. Average conformer predictions per product as configured, then weight product predictions and compute one reaction-level loss per sample. The target repeated in molecular records is not an individual product label.',
        'weight_interpretation': 'Fixed predictive weights, not measured chemical fractions.',
        'compatibility': 'New storage contract; existing HEART and baseline dataset readers must be checked/adapted before training. No checkpoint or atom dictionary is modified.',
        'leakage_scope': 'Sample IDs, structure IDs and RDKit canonical isomeric SMILES checked; no claim of scaffold or unseen-building-block generalization.'
    }
    (root / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--repo', type=Path, default=DEFAULT_REPO, help='Repository provenance only; not imported or modified.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--test-fraction', type=float, default=0.2, help='Fixed independent holdout fraction (0.2).')
    parser.add_argument('--samples-per-shard', type=int, default=128)
    parser.add_argument('--check-only', action='store_true', help='Validate source and split design without writing output.')
    args = parser.parse_args()
    require(close(args.test_fraction, 0.2), 'Benchmark requires fixed --test-fraction 0.2')
    require(args.samples_per_shard > 0, 'samples-per-shard must be positive')
    source, out, repo = (p.expanduser().resolve() for p in (args.source, args.out, args.repo))
    require(source.is_dir(), f'Source not found: {source}')
    require(not out.is_relative_to(source) and not source.is_relative_to(out), 'Source and output must be separate directories')
    if not args.check_only:
        require(not out.exists(), f'Output already exists; refusing overwrite: {out}')
    print(f'Source: {source}\nOutput: {out}\nRepository: {repo}')
    samples, structures, groups, paths = load_source(source)
    print(f'Validated {len(samples)} samples, {len(structures)} structures, {len(structures)*N_CONFORMERS} conformers')
    folds, dev, test = make_splits(samples, args.seed, args.test_fraction)
    if args.check_only:
        print('CHECK PASSED: no files written.')
        return
    # Import before creating output, so a missing dependency leaves no partial data.
    import lmdb  # noqa: F401
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f'.{out.name}.building-', dir=out.parent))
    try:
        build_output(staging, source, repo, samples, structures, groups, paths, folds, dev, test, args)
        require(not out.exists(), f'Output appeared during build: {out}')
        staging.rename(out)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    print(f'BUILD PASSED: {out}')
    print('Next: verify reaction-aware reader and run a training smoke test.')


if __name__ == '__main__':
    main()
