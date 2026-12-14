#!/usr/bin/env python3
"""Materialize frozen HEART Ugi v2 and LNPDB min6 partitions, without changing inputs.

Export: python materialize_continual_splits.py
Recover existing Ugi archives: python materialize_continual_splits.py --resume
Reopen extracted archives: python materialize_continual_splits.py --configure-loader /path/to/extracted/ugi
Requires lmdb, numpy (existing HEART inventory helper), and zstd executable for export.
No training, conformer generation, or new random split. Only trusted local LMDBs.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tarfile
import tempfile
from contextlib import contextmanager

BASE = Path('/project/yli4/ypan/lipid_library')
UGI = BASE / 'lmdb'
UGI_SPLIT = BASE / 'ugi_molecular_split_v2/molecular_split.json'
UGI_VIEW = Path('/project/yli4/ypan/audits/ugi_3d_final_view/final_dataset_view.json')
LNP = BASE / 'lnpdb_heart/lmdb_qc_min6'
UGI_SHA = 'd844e3e6f154bf0b3f39bede8495af25797c02286fa3bed7dc79d4e707b591da'
REPO = Path.home() / 'heart_liver/model_train/heart-molecular-pretraining'
OUTPUT = BASE / 'exports/continual_physical_v2'
EXPECTED = {'ugi': {'train': 15152350, 'valid': 30365}, 'lnpdb': {'train': 9709, 'valid': 498}}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def write_json(p, value):
    Path(p).write_text(json.dumps(value, indent=2, sort_keys=True) + '\n', encoding='utf-8')


def inside(root, rel):
    root = Path(root).resolve()
    p = (root / rel).resolve(strict=True)
    require(root in p.parents and p.is_file(), f'Invalid source path: {p}')
    return p


def ro(path):
    import lmdb
    return lmdb.open(str(path), subdir=False, readonly=True, lock=False,
                     readahead=False, meminit=False, max_readers=32)


def key(i):
    return str(i).encode('ascii')


def feed(h, raw, prefix):
    # Ordered, unambiguous fingerprint of raw molecular bytes + selected 3D count.
    h.update(struct.pack('<Q', len(raw)))
    h.update(raw)
    h.update(bytes([prefix]))


def load_inventory(repo, root, split_file, expected_sha):
    path = repo / 'model/pretrain/lipid_library/create_ugi_molecular_split.py'
    spec = importlib.util.spec_from_file_location('heart_existing_split_inventory', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    require(digest(split_file) == expected_sha, 'Frozen Ugi split SHA mismatch')
    split = read_json(split_file)
    _, paths, sizes, source_sha = mod.inventory(root / 'splits.json')
    require(split['format'] == 'ugi-molecule-split-v2' and split['source_splits_sha256'] == source_sha,
            'Ugi split source mismatch')
    require(split['shards'] == [{'path': str(p.relative_to(root)), 'records': n} for p,n in zip(paths,sizes)],
            'Ugi shard ordering/count mismatch')
    order = split['validation_ordinals']
    total = sum(sizes)
    require(all(type(x) is int and 0 <= x < total for x in order), 'Invalid validation ordinal')
    require(len(set(order)) == len(order) == split['n_valid'] and sum(sizes)-len(order)==split['n_train'], 'Invalid membership counts')
    require(split['seed'] == 1 and split['validation_fraction'] == .002, 'Unexpected Ugi split policy')
    require({'train': split['n_train'], 'valid': split['n_valid']} == EXPECTED['ugi'], 'Unexpected Ugi counts')
    return paths, sizes, order


def read_prefixes(root, view_path, paths, sizes, minimum=1):
    view = read_json(view_path)
    require(view.get('data_index_validated') is True and view.get('all_molecules_with_ge_1_3d_kept') is True,
            'Source 3D view is not validated')
    require(Path(view['source_lmdb_dir']).resolve() == root, '3D view root mismatch')
    for filename, field in [('manifest.json','source_manifest_sha256'),('splits.json','source_splits_sha256'),('quality_report.json','source_quality_report_sha256')]:
        require(digest(root/filename) == view[field], f'Source hash mismatch: {root/filename}')
    rows = view['shards']
    index = {r['lmdb']: r for r in rows}
    require(len(index) == len(rows) == len(paths) == view.get('shard_count', len(rows)), '3D view coverage mismatch')
    result = {}
    for path, size in zip(paths,sizes):
        row = index[str(path.relative_to(root))]
        data = inside(view_path.parent, row['index']).read_bytes()
        require(hashlib.sha256(data).hexdigest() == row['index_sha256'] and len(data) == size == row['n_records'], f'Prefix index mismatch: {path}')
        require(all(minimum <= n <= 10 for n in data), f'Invalid 3D prefix: {path}')
        result[path] = data
    return result


class Writer:
    """Batch writes with map growth; never hold all record payloads in RAM."""
    def __init__(self, path, map_size=64<<20):
        import lmdb
        self.path = path
        self.env = lmdb.open(str(path), subdir=False, map_size=map_size, create=True, meminit=False)
        self.pending = []
        self.pending_bytes = 0
    def add(self, i, raw):
        self.pending.append((key(i), raw))
        self.pending_bytes += len(raw)
        if len(self.pending) >= 256 or self.pending_bytes >= 32<<20:
            self.flush()
    def flush(self):
        import lmdb
        if not self.pending:
            return
        while True:
            try:
                with self.env.begin(write=True) as txn:
                    for k, raw in self.pending:
                        require(txn.put(k, raw, overwrite=False), f'Duplicate output key: {k}')
                break
            except lmdb.MapFullError:
                self.env.set_mapsize(self.env.info()['map_size'] * 2)
        self.pending.clear()
        self.pending_bytes = 0
    def close(self):
        try:
            self.flush()
            self.env.sync()
        finally:
            self.env.close()
    def __enter__(self):
        return self
    def __exit__(self, typ, exc, tb):
        if typ is None:
            self.close()
        else:
            self.env.close()


def verify(path, prefixes, expected=None, per_position=None):
    h = hashlib.sha256()
    env = ro(path)
    try:
        with env.begin() as txn:
            require(txn.stat()['entries'] == len(prefixes), f'Output count mismatch: {path}')
            for i, n in enumerate(prefixes):
                raw = txn.get(key(i))
                require(raw is not None, f'Missing key: {path}:{i}')
                if per_position is not None:
                    one = hashlib.sha256(); feed(one, raw, n)
                    require(one.digest() == per_position[i], f'Validation mapping mismatch: {i}')
                feed(h, raw, n)
    finally:
        env.close()
    actual = h.hexdigest()
    if expected is not None:
        require(actual == expected, f'Ordered record integrity mismatch: {path}')
    return actual


@contextmanager
def archive(path, threads):
    with path.open('xb') as f:
        proc = subprocess.Popen(['zstd','-q','-3',f'-T{threads}','-c'], stdin=subprocess.PIPE, stdout=f)
        try:
            with tarfile.open(fileobj=proc.stdin, mode='w|') as tar:
                yield tar
            proc.stdin.close()
            require(proc.wait() == 0, f'zstd failed: {path}')
        except BaseException:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            raise
    subprocess.run(['zstd','-q','-t',str(path)], check=True)


def add_shard(tar, dataset, split, idx, path, prefixes, content_hash, scratch):
    rel = f'{split}/shard-{idx:05d}.lmdb'
    index = f'{split}/shard-{idx:05d}.3d.bin'
    side = scratch / 'prefix.bin'
    side.write_bytes(prefixes)
    row = {'lmdb': rel, 'index': index, 'n_records': len(prefixes),
           'index_sha256': digest(side), 'lmdb_sha256': digest(path),
           'ordered_record_and_prefix_sha256': content_hash}
    tar.add(path, arcname=f'{dataset}/{rel}', recursive=False)
    tar.add(side, arcname=f'{dataset}/{index}', recursive=False)
    side.unlink()
    return row


def add_split_manifest(tar, dataset, split, rows, source, scratch):
    count = sum(r['n_records'] for r in rows)
    require(count == EXPECTED[dataset][split], f'{dataset}/{split}: unexpected count {count}')
    p = scratch / 'split_manifest.json'
    write_json(p, {'dataset': dataset, 'split': split, 'n_records': count,
                   'source': source, 'shards': rows, 'verified_record_copy': True})
    tar.add(p, arcname=f'{dataset}/{split}/split_manifest.json', recursive=False)
    p.unlink()
    return count


def export_ugi(out, scratch, repo, threads):
    root = UGI.resolve(strict=True)
    paths, sizes, order = load_inventory(repo, root, UGI_SPLIT, UGI_SHA)
    prefixes = read_prefixes(root, UGI_VIEW, paths, sizes)
    valid_pos = {ordinal: i for i, ordinal in enumerate(order)}
    val_path = scratch / 'ugi-valid.lmdb'
    val_counts = bytearray(len(order))
    val_hashes = [None] * len(order)
    train_rows = []; offset = 0
    source = {'original_root': str(root), 'frozen_split_sha256': UGI_SHA,
              'source_3d_view_sha256': digest(UGI_VIEW), 'seed': 1,
              'ordering': 'train: ascending complement of original global ordinals; valid: saved validation_ordinals order'}
    with archive(out/'ugi_train.tar.zst',threads) as tar, Writer(val_path) as val:
        for idx,(path,size) in enumerate(zip(paths,sizes)):
            target = scratch/'ugi-train-shard.lmdb'
            counts = bytearray(); h = hashlib.sha256(); env = ro(path)
            try:
                with env.begin() as txn, Writer(target, max(64<<20, path.stat().st_size*2)) as train:
                    require(txn.stat()['entries']==size, f'Source count changed: {path}')
                    for j,n in enumerate(prefixes[path]):
                        raw = txn.get(key(j))
                        require(raw is not None, f'Missing source key: {path}:{j}')
                        pos = valid_pos.get(offset+j)
                        if pos is None:
                            train.add(len(counts),raw); counts.append(n); feed(h,raw,n)
                        else:
                            val.add(pos,raw); val_counts[pos]=n
                            vh=hashlib.sha256(); feed(vh,raw,n); val_hashes[pos]=vh.digest()
            finally:
                env.close()
            if counts:
                check = verify(target,counts,h.hexdigest())
                train_rows.append(add_shard(tar,'ugi','train',idx,target,counts,check,scratch))
            target.unlink(); Path(str(target)+'-lock').unlink(missing_ok=True)
            offset += size
            if (idx+1)%100==0 or idx+1==len(paths):
                print(f'Ugi: {idx+1}/{len(paths)} source shards, {offset:,} records processed',flush=True)
        add_split_manifest(tar,'ugi','train',train_rows,source,scratch)
    require(all(val_counts) and all(x is not None for x in val_hashes), 'Missing validation positions')
    vh = verify(val_path,val_counts,per_position=val_hashes)
    with archive(out/'ugi_valid.tar.zst',threads) as tar:
        rows=[add_shard(tar,'ugi','valid',0,val_path,val_counts,vh,scratch)]
        add_split_manifest(tar,'ugi','valid',rows,source,scratch)
    val_path.unlink(); Path(str(val_path)+'-lock').unlink(missing_ok=True)


def export_lnpdb(out, scratch, threads):
    root=LNP.resolve(strict=True); split=read_json(root/'splits.json')
    require(split.get('complete') is True and not split.get('smoke'), 'LNPDB split not finalized')
    groups={s:[inside(root,p) for p in split[s]] for s in ('train','valid')}
    paths=groups['train']+groups['valid']
    require(len(paths)==len(set(paths)), 'LNPDB shard overlap/duplication')
    sizes=[]
    for p in paths:
        env=ro(p)
        try:
            with env.begin() as txn: sizes.append(txn.stat()['entries'])
        finally: env.close()
    prefix=read_prefixes(root,root/'final_dataset_view.json',paths,sizes,minimum=6)
    source={'original_root':str(root),'source_splits_sha256':digest(root/'splits.json'),
            'source_3d_view_sha256':digest(root/'final_dataset_view.json'),
            'ordering':'original split list order; original LMDB keys and bytes preserved'}
    for s in ('train','valid'):
        with archive(out/f'lnpdb_{s}.tar.zst',threads) as tar:
            rows=[]
            for i,p in enumerate(groups[s]):
                h=verify(p,prefix[p])
                rows.append(add_shard(tar,'lnpdb',s,i,p,prefix[p],h,scratch))
            add_split_manifest(tar,'lnpdb',s,rows,source,scratch)
        print(f'LNPDB {s}: complete',flush=True)


def configure_loader(root):
    """Build portable loader metadata after both archives for one source are extracted."""
    root=root.resolve(strict=True)
    parts={s:read_json(root/s/'split_manifest.json') for s in ('train','valid')}
    dataset=parts['train']['dataset']
    require(dataset in EXPECTED and parts['valid']['dataset']==dataset,'Mismatched dataset archives')
    require(parts['train']['source']==parts['valid']['source'],'Mismatched source provenance')
    names=['manifest.json','splits.json','quality_report.json','final_dataset_view.json']
    require(not any((root/n).exists() for n in names),'Refusing to overwrite loader metadata')
    rows=[]; splits={}
    for s,part in parts.items():
        require(part['split']==s and part['n_records']==EXPECTED[dataset][s],'Wrong split/count')
        require(part.get('verified_record_copy') is True,'Missing copy verification receipt')
        splits[s]=[]
        for row in part['shards']:
            p=inside(root,row['lmdb']); side=inside(root,row['index'])
            require(p.parent==root/s and side.parent==root/s,'Split file outside assigned directory')
            require(digest(p)==row['lmdb_sha256'] and digest(side)==row['index_sha256'],'Archive member checksum mismatch')
            data=side.read_bytes(); require(len(data)==row['n_records'] and all((6 if dataset=='lnpdb' else 1)<=n<=10 for n in data),'Invalid prefix sidecar')
            splits[s].append(row['lmdb']); rows.append(row)
        require(sum(r['n_records'] for r in part['shards'])==part['n_records'],'Split count mismatch')
    require(len({r['lmdb'] for r in rows})==len(rows),'Duplicate shard')
    manifest={'complete':True,'smoke':False,'kind':'materialized_existing_split','n_records':sum(EXPECTED[dataset].values()),
              'n_shards':len(rows),'shards':rows,'source':parts['train']['source']}
    write_json(root/'manifest.json',manifest)
    write_json(root/'splits.json',{'complete':True,'smoke':False,'manifest_sha256':digest(root/'manifest.json'),
              'n_records':EXPECTED[dataset],**splits})
    write_json(root/'quality_report.json',{'kind':'record_copy_integrity_only','manifest_sha256':digest(root/'manifest.json'),
               'note':'Not new chemical QC or a leakage certification. Original QC retained in export provenance.'})
    write_json(root/'final_dataset_view.json',{'kind':'existing_Ugi_3d_prefix_index','data_index_validated':True,
               'all_molecules_with_ge_1_3d_kept':True,'source_lmdb_dir':str(root),'shard_count':len(rows),
               'source_manifest_sha256':digest(root/'manifest.json'),'source_splits_sha256':digest(root/'splits.json'),
               'source_quality_report_sha256':digest(root/'quality_report.json'),'shards':rows})
    print(f'Loader metadata ready: {root}; omit old Ugi molecular ordinal arguments for this physical copy.',flush=True)
    print('Use the matching new splits.json and final_dataset_view.json. Existing production launcher guards may require a reviewed update.',flush=True)


def verify_resume_ugi(path, split):
    """Verify existing archive contents against embedded copy receipts, without extraction."""
    require(path.is_file() and path.stat().st_size > 0, f'Missing archive: {path}')
    prefix = f'ugi/{split}/'
    manifest_name = prefix + 'split_manifest.json'
    members = {}; manifest = None
    print(f'Verifying existing archive: {path}', flush=True)
    with subprocess.Popen(['zstd', '-q', '-dc', str(path)], stdout=subprocess.PIPE) as proc:
        try:
            with tarfile.open(fileobj=proc.stdout, mode='r|') as tar:
                for member in tar:
                    name = member.name
                    require(member.isfile() and name.startswith(prefix) and name not in members,
                            f'Unexpected/duplicate archive member: {name}')
                    require(manifest is None, 'Unexpected member after split manifest')
                    with tar.extractfile(member) as f:
                        if name == manifest_name:
                            require(member.size <= 64 << 20, 'Oversized split manifest')
                            manifest = json.load(f)
                            members[name] = (None, member.size)
                        else:
                            h = hashlib.sha256()
                            for block in iter(lambda: f.read(4 << 20), b''):
                                h.update(block)
                            members[name] = (h.hexdigest(), member.size)
            # Drain remaining tar padding and check decompressor exit status.
            while proc.stdout.read(4 << 20):
                pass
            require(proc.wait() == 0, f'zstd verification failed: {path}')
        except BaseException:
            proc.kill() if proc.poll() is None else None
            proc.wait()
            raise
    require(isinstance(manifest, dict), 'Missing split manifest')
    require(manifest['dataset'] == 'ugi' and manifest['split'] == split
            and manifest['n_records'] == EXPECTED['ugi'][split]
            and manifest.get('verified_record_copy') is True, 'Ugi split receipt mismatch')
    source = manifest['source']
    require(digest(UGI_SPLIT) == UGI_SHA and source['frozen_split_sha256'] == UGI_SHA
            and source['source_3d_view_sha256'] == digest(UGI_VIEW)
            and Path(source['original_root']).resolve() == UGI.resolve()
            and source['seed'] == 1, 'Ugi archive source mismatch')
    expected_names = {manifest_name}; count = 0
    for row in manifest['shards']:
        lmdb_name = 'ugi/' + row['lmdb']; index_name = 'ugi/' + row['index']
        require(lmdb_name.startswith(prefix) and index_name.startswith(prefix)
                and lmdb_name not in expected_names and index_name not in expected_names
                and lmdb_name != index_name, 'Duplicate/wrong split receipt member')
        require(members[lmdb_name][0] == row['lmdb_sha256']
                and members[index_name] == (row['index_sha256'], row['n_records']),
                f'Archive member checksum mismatch: {lmdb_name}')
        expected_names.update((lmdb_name, index_name)); count += row['n_records']
    require(set(members) == expected_names and count == EXPECTED['ugi'][split],
            'Ugi archive coverage/count mismatch')
    print(f'Reusing verified Ugi {split}: {count:,} records', flush=True)


def export(args):
    out=args.output.resolve(); partial=out.with_name(out.name+'.partial')
    for source in (UGI.resolve(),LNP.resolve(),UGI_SPLIT.parent.resolve(),UGI_VIEW.parent.resolve()):
        require(out!=source and source not in out.parents and out not in source.parents,'Output overlaps source')
    require(not out.exists(), 'Final output already exists')
    if args.resume:
        require(partial.is_dir() and not partial.is_symlink(), 'Partial directory missing or symlinked')
        require({p.name for p in partial.iterdir()} == {'ugi_train.tar.zst', 'ugi_valid.tar.zst'},
                'Resume requires exactly the two existing Ugi archives; preserve/review other files')
    else:
        require(not partial.exists(), 'Partial directory exists; preserve/review it before retrying')
    require(shutil.which('zstd') is not None,'zstd executable not available')
    import lmdb  # fail before creating output if dependency is absent
    out.parent.mkdir(parents=True,exist_ok=True); partial.mkdir(exist_ok=args.resume)
    scratch_parent=args.scratch.resolve() if args.scratch else partial
    require(scratch_parent.is_dir(),'Scratch parent missing')
    for source in (UGI.resolve(),LNP.resolve(),UGI_SPLIT.parent.resolve(),UGI_VIEW.parent.resolve()):
        require(scratch_parent!=source and source not in scratch_parent.parents,'Scratch overlaps source')
    with tempfile.TemporaryDirectory(prefix='heart-materialize-',dir=scratch_parent) as work:
        scratch=Path(work)
        if args.resume:
            for split in ('train', 'valid'):
                verify_resume_ugi(partial / f'ugi_{split}.tar.zst', split)
        else:
            export_ugi(partial,scratch,args.repo.resolve(),args.threads)
        export_lnpdb(partial,scratch,args.threads)
    provenance=partial/'provenance'; provenance.mkdir()
    for dataset,root,view in [('ugi',UGI,UGI_VIEW),('lnpdb',LNP,LNP/'final_dataset_view.json')]:
        dest=provenance/dataset; dest.mkdir()
        for n in ['manifest.json','splits.json','quality_report.json']:
            shutil.copyfile(root/n,dest/n)
        shutil.copyfile(view,dest/'original_final_dataset_view.json')
    shutil.copyfile(UGI_SPLIT,provenance/'ugi/molecular_split.json')
    write_json(partial/'dataset_manifest.json',{'counts':EXPECTED,'ugi_split_sha256':UGI_SHA,
               'record_copy':'raw LMDB values preserved; 3D prefix indices remapped; no new split or conformers',
               'sampling_fractions':{'A':{'general':.38332409,'ugi':.61667591},'B':{'general':.38332409,'ugi':.56667591,'lnpdb':.05}},
               'general_dataset':'not included; existing ligand LMDBs required for continual training',
               'limitations':'Record-level membership only; not a canonical identity or experimental holdout audit. Original view JSONs in provenance are receipts, not relocatable loader inputs.'})
    (partial/'README.md').write_text('''# HEART physical continual datasets\n\nExtract the train and valid archives for each source into the same directory using `tar --zstd -xf <archive> -C <destination>`. They create `ugi/train`, `ugi/valid`, `lnpdb/train`, `lnpdb/valid`. Each contains dense integer-keyed LMDB shards and one-byte 3D prefix sidecars. Do not sample all ten raw slots indiscriminately.\n\nRun `python materialize_continual_splits.py --configure-loader <destination>/ugi` (and similarly for `lnpdb`) once after extraction to create root-level splits and 3D view metadata. The source-weighted loader can use the physical split lists instead of old Ugi ordinal exclusions; the current strict HPC launchers may need a reviewed update. Do not change running jobs.\n\nThe four archives preserve current membership and ordered raw records with aligned 3D prefix counts. Runtime 2D augmentation, seed and source sampling still require matching training code and settings. Exact training trajectory is not certified. Original QC and split JSONs are historical provenance, not a new chemical QC or identity-leakage certification.\n''',encoding='utf-8')
    shutil.copyfile(Path(__file__).resolve(),partial/'materialize_continual_splits.py')
    files=sorted(p for p in partial.rglob('*') if p.is_file())
    (partial/'checksums.sha256').write_text(''.join(f'{digest(p)}  {p.relative_to(partial)}\n' for p in files),encoding='utf-8')
    require(not out.exists(),'Output appeared during export')
    partial.rename(out)
    print(f'EXPORT COMPLETE: {out}',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=OUTPUT)
    ap.add_argument('--repo',type=Path,default=REPO)
    ap.add_argument('--scratch',type=Path,help='Existing approved scratch directory (default: partial output)')
    ap.add_argument('--threads',type=int,default=2)
    ap.add_argument('--configure-loader',type=Path)
    ap.add_argument('--resume',action='store_true',help='Reuse the two verified Ugi archives in the existing .partial directory')
    args=ap.parse_args(); require(args.threads>=1,'threads must be positive')
    if args.configure_loader: configure_loader(args.configure_loader)
    else: export(args)


if __name__=='__main__': main()
