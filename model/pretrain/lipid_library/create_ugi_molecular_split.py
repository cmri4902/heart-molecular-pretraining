#!/usr/bin/env python3
"""Create a frozen record-level Ugi split index; never modify existing LMDBs.

Compatible with the ugi-molecule-split-v2 index format proposed for the later
continual loader. This script does not change any training or sampler code.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

DEFAULT_SPLITS = Path('/project/yli4/ypan/lipid_library/lmdb/splits.json')
DEFAULT_OUTPUT = Path('/project/yli4/ypan/lipid_library/ugi_molecular_split_v2/molecular_split.json')


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def count_records(path):
    import lmdb
    env = lmdb.open(str(path), subdir=False, readonly=True, lock=False,
                    readahead=False, meminit=False)
    try:
        with env.begin() as txn:
            n = int(txn.stat()['entries'])
            if n <= 0 or txn.get(b'0') is None or txn.get(str(n-1).encode('ascii')) is None:
                raise ValueError(f'Empty shard or unexpected integer-key convention: {path}')
            return n
    finally:
        env.close()


def inventory(splits_path, reader=count_records):
    splits_path = Path(splits_path).resolve(strict=True)
    root = splits_path.parent
    raw = splits_path.read_bytes()
    meta = json.loads(raw)
    if meta.get('complete') is not True or meta.get('smoke'):
        raise ValueError('Original split is not finalized production data')
    manifest_raw = (root / 'manifest.json').read_bytes()
    if sha(manifest_raw) != meta['manifest_sha256']:
        raise ValueError('Original manifest SHA-256 mismatch')
    manifest = json.loads(manifest_raw)
    if manifest.get('complete') is not True or manifest.get('smoke'):
        raise ValueError('Original manifest is not finalized production data')

    def resolve(rel):
        p = (root / rel).resolve(strict=True)
        if not p.is_file() or os.path.commonpath([root, p]) != str(root):
            raise ValueError(f'Invalid shard path: {p}')
        return p

    train = [resolve(p) for p in meta['train']]
    valid = [resolve(p) for p in meta['valid']]
    paths = sorted(train + valid, key=str)
    if not train or not valid or len(paths) != len(set(paths)):
        raise ValueError('Empty or overlapping original shard partitions')
    rows = manifest['shards']
    expected = {resolve(row['lmdb']): int(row['n_records']) for row in rows}
    if len(expected) != len(rows) or set(expected) != set(paths):
        raise ValueError('Shard inventory differs from manifest')
    if any(sum(expected[p] for p in part) != int(meta['n_records'][name])
           for name, part in [('train', train), ('valid', valid)]):
        raise ValueError('Original split counts differ from manifest')
    sizes = []
    for i, p in enumerate(paths, 1):
        n = reader(p)
        if n <= 0 or n != expected[p]:
            raise ValueError(f'Shard count mismatch: {p}: {n} != {expected[p]}')
        sizes.append(n)
        if i % 500 == 0 or i == len(paths):
            print(f'Checked {i}/{len(paths)} shards', flush=True)
    if sum(sizes) != int(manifest['n_records']):
        raise ValueError('Total count differs from original manifest')
    return root, paths, sizes, sha(raw)


def build(splits_path, seed=1, fraction=.002, reader=count_records):
    if not 0 < fraction < 1:
        raise ValueError('Validation fraction must be between 0 and 1')
    root, paths, sizes, source_sha = inventory(splits_path, reader)
    total = sum(sizes)
    n_valid = round(total * fraction)
    if not 0 < n_valid < total:
        raise ValueError('Split would leave an empty partition')
    rng = np.random.Generator(np.random.PCG64(seed))
    order = rng.permutation(np.sort(rng.choice(total, n_valid, replace=False)))
    if len(np.unique(order)) != n_valid or np.any(order < 0) or np.any(order >= total):
        raise RuntimeError('Invalid sampled ordinals')
    return {'format': 'ugi-molecule-split-v2', 'source_splits_sha256': source_sha,
            'seed': int(seed), 'validation_fraction': float(fraction),
            'shards': [{'path': os.path.relpath(p, root), 'records': n}
                       for p, n in zip(paths, sizes)],
            'n_train': total-n_valid, 'n_valid': n_valid,
            'validation_ordinals': order.tolist()}


def write_new(output, payload):
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, separators=(',', ':')) + '\n').encode('utf-8')
    # Publish complete bytes atomically, and refuse to replace an existing file.
    fd, tmp = tempfile.mkstemp(prefix='.molecular_split.', dir=output.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, output)
    finally:
        os.unlink(tmp)
    return sha(raw)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--splits', type=Path, default=DEFAULT_SPLITS)
    ap.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--fraction', type=float, default=.002)
    args = ap.parse_args()
    source_root = args.splits.resolve(strict=True).parent
    out = args.output.resolve()
    if os.path.commonpath([source_root, out]) == str(source_root):
        ap.error('Output must be outside the original LMDB directory')
    if out.exists():
        ap.error(f'Output already exists; refusing overwrite: {out}')
    payload = build(args.splits, args.seed, args.fraction)
    digest = write_new(out, payload)
    cdf = np.cumsum([s['records'] for s in payload['shards']])
    covered = len(np.unique(np.searchsorted(cdf, payload['validation_ordinals'], side='right')))
    print('Training:', payload['n_train'])
    print('Validation:', payload['n_valid'])
    print(f'Validation shard coverage: {covered}/{len(cdf)}')
    print('SHA-256:', digest)
    print('Output:', out)
    print('Original LMDBs and training code unchanged. Split index only; loader integration pending.')


if __name__ == '__main__':
    main()
