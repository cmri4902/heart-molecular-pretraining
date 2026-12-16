#!/usr/bin/env python3
"""Convert existing V2 NPZ records to molecular LMDB shards and a fixed train/test split.
No conformer generation, training, network access, or modification of source files.
Run only on trusted local data. Requires numpy, scikit-learn, lmdb and existing repository.
"""
import argparse
import collections
import csv
import hashlib
import importlib.util
import json
import math
import pickle
import shutil
import tempfile
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    require(bool(rows), f'Empty table: {path.name}')
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def unique(rows, key):
    d = {r[key]: r for r in rows}
    require(len(d) == len(rows) and all(d), f'Duplicate/empty {key}')
    return d


def load_inputs(src):
    manifest = json.loads((src / 'manifest.json').read_text())
    require(manifest['version'].endswith('recovery-v2'), 'Expected V2 recovery manifest')
    require(manifest['all_samples_3d_ready'], 'Incomplete conformer coverage')
    names = ['samples.csv', 'structures.csv', 'sample_products.csv', 'all_products.csv']
    for name in names:
        require(sha(src / name) == manifest['table_sha256'][name], f'Input checksum mismatch: {name}')
    samples, structures, links, products = (read_csv(src / n) for n in names)
    s = unique(samples, 'sample_id'); m = unique(structures, 'structure_id')
    require((len(s), len(m), len(links), len(products)) == (1056, 1452, 1452, 1452), 'Unexpected V2 inventory counts')
    def triples(rows):
        return {(r['sample_id'], r['role'], r['structure_id']) for r in rows}
    require(triples(links) == triples(products) and len(triples(links)) == 1452, 'Product tables disagree')
    groups = collections.defaultdict(list)
    for p in products:
        sid, mid = p['sample_id'], p['structure_id']
        require(sid in s and mid in m, 'Unknown sample or structure ID')
        require(p['record_path'] == m[mid]['record_path'], 'Record path mismatch')
        require(int(p['n_valid_3d']) == int(m[mid]['n_valid_3d']) == 10, 'Expected 10 conformers')
        require(math.isfinite(float(s[sid]['target_log2'])) and float(p['target_log2']) == float(s[sid]['target_log2']), 'Inconsistent target')
        groups[sid].append(p)
    require(set(groups) == set(s), 'Missing sample products')
    require({p['structure_id'] for p in products} == set(m), 'Unreferenced structures')
    counts = collections.Counter()
    for sid, ps in groups.items():
        row = s[sid]; n = int(row['n_products']); counts[n] += 1
        require(n == len(ps) == (2 if row['anhydride'] in ('A6','A7','A8') else 1), 'Unexpected product count')
        require({p['role'] for p in ps} == ({'primary','secondary'} if n == 2 else {'primary'}), 'Wrong product roles')
        for p in ps:
            require(p['structure_id'] == row[p['role'] + '_structure_id'], 'Sample mapping mismatch')
            require(float(p['product_loss_weight']) == 1/n, 'Unexpected product weight')
    require(counts == {1:660, 2:396}, 'Unexpected sample distribution')
    return manifest, s, m, products, groups


def connectivity_groups(samples, structures, products):
    # Union samples sharing any non-isomeric molecular connectivity, transitively.
    parent = {s:s for s in samples}
    def find(s):
        while parent[s] != s:
            parent[s] = parent[parent[s]]; s = parent[s]
        return s
    def union(a,b):
        a,b = find(a),find(b)
        if a != b: parent[max(a,b)] = min(a,b)
    seen = {}
    for p in products:
        sid = p['sample_id']; c = structures[p['structure_id']]['connectivity']
        require(bool(c), 'Missing connectivity')
        union(sid, seen.setdefault(c,sid))
    return {s:find(s) for s in samples}


def make_split(samples, structures, products, seed, test_fraction):
    """Fixed holdout; no CV assignments here. Groups are never divided."""
    ids = np.array(sorted(samples))
    group_map = connectivity_groups(samples, structures, products)
    g = np.array([group_map[s] for s in ids])
    require(len(set(g)) >= 6, 'Insufficient connectivity groups for holdout and future 5-fold CV')
    # Select a split by sample count and product-count balance, never by target.
    # GroupShuffleSplit's fraction refers to groups, not samples.
    candidates = GroupShuffleSplit(n_splits=128, test_size=test_fraction, random_state=seed)
    dual = np.array([int(samples[s]['n_products']) == 2 for s in ids])
    best = None
    for tr, te in candidates.split(ids, groups=g):
        if len(set(g[tr])) < 5 or not dual[tr].any() or not dual[te].any() or dual[tr].all() or dual[te].all():
            continue
        score = abs(len(te)/len(ids)-test_fraction) + abs(dual[te].mean()-dual.mean())
        if best is None or score < best[0]: best = (score, tr, te)
    require(best is not None, 'No feasible grouped split; inspect connectivity groups')
    _, tr, te = best
    require(set(g[tr]).isdisjoint(g[te]), 'Connectivity leakage')
    require(set(tr).isdisjoint(te) and len(tr)+len(te)==len(ids), 'Partition coverage mismatch')
    rows = {'train': [], 'test': []}
    for part, ix in [('train',tr),('test',te)]:
        for i in ix:
            sid = str(ids[i]); sample = samples[sid]
            m1 = sample['primary_structure_id']; m2 = sample['secondary_structure_id']
            rows[part].append(dict(sample_id=sid, smiles_1=structures[m1]['smiles'],
                smiles_2=structures[m2]['smiles'] if m2 else '', structure_id_1=m1,
                structure_id_2=m2, weight_1=0.5 if m2 else 1.0,
                weight_2=0.5 if m2 else 0.0, target_log2=float(sample['target_log2']),
                connectivity_group=str(g[i])))
    return rows


def load_record(src, row):
    p = (src / row['record_path']).resolve(strict=True)
    require(src in p.parents and p.is_file(), 'Invalid NPZ path')
    require(sha(p)==row['record_sha256'], 'NPZ checksum mismatch')
    with np.load(p, allow_pickle=False) as z:
        atoms=z['atoms']; coords=z['coordinates']; meta=json.loads(z['metadata'].item())
    require(meta['structure_id']==row['structure_id'] and meta['smiles']==row['smiles'], 'NPZ identity mismatch')
    require(atoms.ndim==1 and atoms.dtype.kind in ('U','S') and len(atoms)==int(row['total_atoms']), 'Atom shape mismatch')
    require(coords.shape==(10,len(atoms),3) and coords.dtype==np.float32 and np.isfinite(coords).all(), 'Invalid coordinate array')
    require(meta['n_valid_3d']==10 and meta['status']=='3D_READY', 'Invalid NPZ status')
    # Preserve atom order, explicit hydrogen, and all coordinate values.
    return {'smi':row['smiles'], 'atoms':atoms.tolist(), 'coordinates':[c.copy() for c in coords]}


def load_writer(repo):
    path=repo/'model/pretrain/lipid_library/materialize_continual_splits.py'
    spec=importlib.util.spec_from_file_location('_existing_lmdb_writer',path)
    module=importlib.util.module_from_spec(spec)
    old=sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode=True; spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode=old
    return module.Writer


def write_shards(src, out, structures, Writer, shard_size):
    import lmdb
    index=[]; receipts=[]
    ids=sorted(structures)
    for start in range(0,len(ids),shard_size):
        subset=ids[start:start+shard_size]; rel=f'3d/shards/shard-{start//shard_size:05d}.lmdb'; path=out/rel
        expected=[]
        with Writer(path) as writer:
            for key, mid in enumerate(subset):
                rec=load_record(src, structures[mid]); raw=pickle.dumps(rec,protocol=4)
                writer.add(key,raw); expected.append(hashlib.sha256(raw).digest())
                index.append(dict(structure_id=mid,lmdb_path=rel,lmdb_key=key,n_conformers=10))
        # Verify every record, not only the first and last keys.
        env=lmdb.open(str(path),subdir=False,readonly=True,lock=False,readahead=False)
        try:
            with env.begin() as txn:
                require(txn.stat()['entries']==len(subset), 'LMDB record count mismatch')
                for key,h in enumerate(expected):
                    raw=txn.get(str(key).encode('ascii'))
                    require(raw is not None and hashlib.sha256(raw).digest()==h, 'LMDB readback mismatch')
        finally: env.close()
        lock=Path(str(path)+'-lock'); lock.unlink(missing_ok=True)
        receipts.append(dict(path=rel,records=len(subset),sha256=sha(path)))
    return index,receipts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[2]); p.add_argument('--shard-size',type=int,default=256)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--test-fraction',type=float,default=.2,help='Requested holdout fraction; groups remain intact')
    p.add_argument('--check-only',action='store_true',help='Validate all inputs and planned splits without writing output')
    a=p.parse_args(); src=a.source.resolve(strict=True); out=a.out.resolve()
    require(a.shard_size>0 and 0<a.test_fraction<1, 'Invalid options')
    require(src!=out and src not in out.parents and out not in src.parents, 'Output must be separate from source')
    manifest,samples,structures,products,groups=load_inputs(src)
    partitions=make_split(samples,structures,products,a.seed,a.test_fraction)
    for name, rows in partitions.items():
        print(name, 'samples:',len(rows),'groups:',len({r['connectivity_group'] for r in rows}),
              'dual products:',sum(bool(r['structure_id_2']) for r in rows))
    if a.check_only:
        for row in structures.values(): load_record(src,row)
        print('PASS: 1056 samples, 1452 structures, 14520 conformers; all inputs and holdout checked. No files written.')
        return
    require(not out.exists(), 'Output exists; refusing overwrite')
    Writer=load_writer(a.repo.resolve()); out.parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(tempfile.mkdtemp(prefix=out.name+'.partial-',dir=out.parent))
    try:
        (tmp/'shared/splits').mkdir(parents=True); (tmp/'3d/shards').mkdir(parents=True)
        for name in ['samples.csv','structures.csv','sample_products.csv','all_products.csv']:
            shutil.copy2(src/name,tmp/'shared'/name)
        # Explicit prediction aggregation weight, distinct from old independent-product loss weight.
        write_csv(tmp/'shared/product_mapping.csv',[dict(sample_id=p['sample_id'],role=p['role'],structure_id=p['structure_id'],aggregation_weight=float(p['product_loss_weight'])) for p in products])
        for name,rows in partitions.items(): write_csv(tmp/f'shared/splits/{name}.csv',rows)
        index,receipts=write_shards(src,tmp,structures,Writer,a.shard_size)
        write_csv(tmp/'3d/structure_index.csv',index)
        receipt=dict(complete=True,source_manifest_sha256=sha(src/'manifest.json'),n_samples=len(samples),n_structures=len(structures),n_conformers=10*len(structures),alpha=.5,target='target_log2',train_samples=len(partitions['train']),test_samples=len(partitions['test']),requested_test_fraction=a.test_fraction,actual_test_fraction=len(partitions['test'])/len(samples),split_seed=a.seed,cv_generated=False,split_policy='Fixed group holdout on connected components of shared product connectivity; 128 candidate group splits scored using sample count and dual-product balance only; no target used; future 5-fold GroupKFold within training pool',record_format='pickle protocol 4, ASCII integer keys, smi/atoms/coordinates',shards=receipts,files={str(p.relative_to(tmp)):sha(p) for p in sorted(tmp.rglob('*.csv'))},limitations='Storage and splits only. No model-specific tokenization, graph features, training, geometry regeneration or biological mixture validation.')
        (tmp/'manifest.json').write_text(json.dumps(receipt,indent=2)+'\n')
        require(not out.exists(),'Output appeared during conversion')
        tmp.rename(out)
    except BaseException:
        shutil.rmtree(tmp,ignore_errors=True); raise
    print('PASS: dataset written to',out)


if __name__=='__main__': main()
