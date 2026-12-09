"""Verify v2 split and shared physical LMDB access without training or GPU."""
import hashlib
import importlib.util
import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def create_split(source, output, seed=1, fraction=.002):
    path = Path(__file__).resolve().parents[1] / 'lipid_library/create_ugi_molecular_split.py'
    spec = importlib.util.spec_from_file_location('ugi_split_creator_test', path)
    creator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(creator)
    payload = creator.build(source, seed, fraction)
    return creator.write_new(output, payload)


@pytest.fixture(params=['simulated', 'real'])
def inventory(request, tmp_path, monkeypatch):
    sizes = [19, 7, 31, 11, 23, 9]
    paths = [tmp_path / ('shard_%02d.lmdb' % i) for i in range(len(sizes))]
    store, opened = {}, set()
    if request.param == 'real':
        lmdb = pytest.importorskip('lmdb')
    else:
        class Txn:
            def __init__(self, records): self.records = records
            def __enter__(self): return self
            def __exit__(self, *exc): pass
            def stat(self): return {'entries': len(self.records)}
            def get(self, key): return self.records.get(key)
        class Env:
            def __init__(self, path):
                assert path not in opened, 'duplicate environment open'
                self.path = path
                opened.add(path)
            def begin(self): return Txn(store[self.path])
            def close(self): opened.remove(self.path)
        lmdb = SimpleNamespace(open=lambda p, **kw: Env(str(p)))
        monkeypatch.setitem(sys.modules, 'lmdb', lmdb)
    for s, (p, n) in enumerate(zip(paths + [tmp_path / "general.lmdb", tmp_path / "lnpdb.lmdb"], sizes + [100, 30])):
        records = {str(k).encode(): pickle.dumps({'smi': '%d:%d' % (s,k),
                   'coordinates': list(range(10))}) for k in range(n)}
        if request.param == 'real':
            env = lmdb.open(str(p), subdir=False, map_size=2**20)
            with env.begin(write=True) as txn:
                for key, val in records.items(): txn.put(key, val)
            env.close()
        else:
            p.touch()
            store[str(p)] = records
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'complete': True, 'n_records': sum(sizes), 'shards': [
        {'lmdb': p.name, 'n_records': n} for p,n in zip(paths,sizes)]}))
    source = tmp_path / 'splits.json'
    source.write_text(json.dumps({'complete': True,
        'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
        'train': [p.name for p in paths[:-1]], 'valid': [paths[-1].name],
        'n_records': {'train': sum(sizes[:-1]), 'valid': sizes[-1]}}))
    file = Path(__file__).resolve().parents[2] / 'unimol/data/source_weighted_dataset.py'
    spec = importlib.util.spec_from_file_location('swd_v2_test', file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m, source, paths, sizes


def test_membership_physical_keys_and_shared_handles(inventory, tmp_path):
    m, source, paths, sizes = inventory
    original = source.read_bytes()
    a, b = tmp_path/'a.json', tmp_path/'b.json'
    create_split(source,a,1,.2)
    create_split(source,b,1,.2)
    assert a.read_bytes() == b.read_bytes()
    assert source.read_bytes() == original
    with pytest.raises(FileExistsError): create_split(source,a,1,.2)
    part = m.load_ugi_molecular_split(source,a,hashlib.sha256(a.read_bytes()).hexdigest())
    order = part['validation_ordinals']
    assert len(order) == len(set(order)) == 20
    assert part['n_train'] == 80 and list(order) != sorted(order)
    assert len(set(np.searchsorted(np.cumsum(sizes),order,side='right'))) > 1
    prefixes = {str(p): bytes([k%10+1 for k in range(n)]) for p,n in zip(paths,sizes)}
    train = m.SourceWeightedLMDBDataset([{'name':'virtual_ugi','lmdbs':part['paths'],
        'fraction':1.,'exclude_ordinals':order}],group_size=8,n_groups=100,seed=11,
        max_open_envs=2,three_d_counts={'virtual_ugi':prefixes})
    valid = m.ConcatLMDBDataset(part['paths'],selected_ordinals=order,max_open_envs=2,
        three_d_counts={i:prefixes[str(p)] for i,p in enumerate(paths)})
    starts = np.r_[0,np.cumsum(sizes)[:-1]]
    heldout = set()
    for i in range(len(valid)):
        _,s,k = valid.locate(i)
        assert starts[s]+k == order[i]
        assert valid[i]['smi'] == '%d:%d' % (s,k)
        assert len(valid[i]['coordinates']) == k%10+1
        heldout.add((s,k))
    for epoch in (1,2):
        train.set_epoch(epoch)
        for group in range(100):
            locs = [train.locate(group*8+i)[1:] for i in range(8)]
            assert len(set(locs)) == 8 and set(locs).isdisjoint(heldout)
            for i,(s,k) in enumerate(locs):
                row = train[group*8+i]
                assert row['smi'] == '%d:%d' % (s,k)
                assert len(row['coordinates']) == k%10+1
            assert valid[group%len(valid)]['smi']
    train.close()
    assert valid[0]['smi']
    valid.close()
    assert not m._SHARED_ENVS and train.source_records == [80]
    reversed_ds = m.ConcatLMDBDataset(part['paths'],selected_ordinals=order[::-1])
    assert valid.manifest_digest() != reversed_ds.manifest_digest()
    reversed_ds.close()
    with pytest.raises(ValueError,match='SHA-256'):
        m.load_ugi_molecular_split(source,a,'0'*64)


def test_exact_complement_and_rejection(inventory,tmp_path):
    m, source, paths, sizes = inventory
    rng = np.random.default_rng(67)
    for n in range(2,101):
        for k in (1,n//2,n-1):
            excluded = rng.choice(n,k,replace=False)
            thresholds = m._complement_thresholds(excluded,n)
            ranks = np.arange(n-k)
            actual = ranks + np.searchsorted(thresholds,ranks,side='right')
            assert np.array_equal(actual,np.setdiff1d(np.arange(n),excluded))
    for invalid in ([1,1],[-1,2],[1.1,2.0]):
        with pytest.raises(ValueError): m._checked_ordinals(invalid,10)
    a = tmp_path/'split.json'
    create_split(source,a,1,.2)
    payload = json.loads(a.read_text())
    payload['validation_ordinals'][0] = payload['validation_ordinals'][1]
    a.write_text(json.dumps(payload))
    with pytest.raises(ValueError,match='duplicate'):
        m.load_ugi_molecular_split(source,a)


def test_fork_with_live_parent_handles(inventory, tmp_path):
    import os
    import multiprocessing
    m, source, paths, sizes = inventory
    if not hasattr(m.lmdb, '__version__') or not hasattr(os, 'fork'):
        pytest.skip('requires real python-lmdb on a fork-capable system')
    a = tmp_path/'split.json'
    create_split(source,a,1,.2)
    part = m.load_ugi_molecular_split(source,a)
    train = m.SourceWeightedLMDBDataset([{'name':'virtual_ugi','lmdbs':part['paths'],
        'fraction':1.,'exclude_ordinals':part['validation_ordinals']}],group_size=8,n_groups=10,seed=11,max_open_envs=2)
    valid = m.ConcatLMDBDataset(part['paths'],selected_ordinals=part['validation_ordinals'],max_open_envs=2)
    expected = (train[0]['smi'], valid[0]['smi'])
    def child():
        train._read_record.cache_clear()
        valid.__getitem__.cache_clear()
        assert (train[0]['smi'],valid[0]['smi']) == expected
        train.close()
        valid.close()
    p = multiprocessing.get_context('fork').Process(target=child)
    p.start()
    p.join(20)
    if p.is_alive():
        p.terminate(); p.join(); pytest.fail('forked LMDB reader hung')
    assert p.exitcode == 0
    assert (train[0]['smi'], valid[0]['smi']) == expected
    train.close(); valid.close()


def test_both_arms_share_partition_and_replay(inventory, tmp_path):
    m, source, paths, sizes = inventory
    split = tmp_path / 'shared.json'
    create_split(source, split, 1, .2)
    part = m.load_ugi_molecular_split(source, split)
    v = part['validation_ordinals']
    general, _ = m.derive_general_replay_fraction(100, part['n_train'])
    valid_digests, general_counts, lnpdb_counts = [], [], []
    for f in (0., .05):
        vu, ln, g = m.arm_presentation_fractions(general, f)
        assert g == general and abs(vu + ln + g - 1.) < 1e-12
        sources = [{'name':'general', 'lmdbs':[str(tmp_path/'general.lmdb')], 'fraction':g}]
        if ln:
            sources.append({'name':'lnpdb','lmdbs':[str(tmp_path/'lnpdb.lmdb')], 'fraction':ln})
        sources.append({'name':'virtual_ugi','lmdbs':part['paths'], 'fraction':vu,
                        'exclude_ordinals':v})
        train = m.SourceWeightedLMDBDataset(sources,group_size=20,n_groups=50,seed=1,max_open_envs=2)
        valid = m.ConcatLMDBDataset(part['paths'],selected_ordinals=v,max_open_envs=2)
        valid_digests.append(valid.manifest_digest())
        heldout = {(valid.db_paths[sh], k) for _,sh,k in map(valid.locate,range(len(valid)))}
        counts = {'general':0,'virtual_ugi':0,'lnpdb':0}
        for j in range(len(train)):
            si,sh,k=train.locate(j)
            name=train.source_names[si]
            counts[name]+=1
            if name=='virtual_ugi':
                assert (train.db_paths[sh],k) not in heldout
        general_counts.append(counts['general'])
        lnpdb_counts.append(counts['lnpdb'])
        assert train.source_records[train.source_names.index('virtual_ugi')] == 80
        train.close(); valid.close()
    assert valid_digests[0]==valid_digests[1]
    assert general_counts[0]==general_counts[1]
    assert lnpdb_counts==[0,50]
