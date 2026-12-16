#!/usr/bin/env python3
"""Independent HEART conformer reconstruction with sample-level views."""
import argparse
import collections
import concurrent.futures as cf
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import time

import numpy as np
import rdkit
from rdkit import Chem
from rdkit.Chem import AllChem
from openpyxl import load_workbook

VERSION = 'heart-finetune-recovery-v2'
POLICY = dict(target=10, atom_limit=512, seed_start=1000, random_coords=True,
              embed_iterations=100, embed_timeout=15, mmff_iters=3000,
              max_attempts=20, zero_attempts=50, rmsd_threshold=0.5, bond_ratio_min=0.65, bond_ratio_max=1.40,
              nonbond_min_angstrom=0.65)

def digest(s): return hashlib.sha256(s.encode()).hexdigest()
def filehash(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def atomic_json(p, data):
    p=Path(p); tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+'\n'); os.replace(tmp,p)
def csvwrite(p, rows):
    if not rows: raise ValueError(f'empty table: {p}')
    fields=list(dict.fromkeys(k for r in rows for k in r))
    tmp=p.with_suffix(p.suffix+'.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    os.replace(tmp,p)
def csvread(p):
    with open(p,newline='') as f: return list(csv.DictReader(f))
def canonical(s):
    m=Chem.MolFromSmiles(s)
    if m is None: raise ValueError('Invalid SMILES')
    return Chem.MolToSmiles(m,canonical=True,isomericSmiles=True)
def load_inventory(path):
    w=load_workbook(path,read_only=True,data_only=True)
    try:
        candidates=[(s,next(s.values)) for s in w if 'Code' in next(s.values,())]
        if len(candidates)!=1: raise ValueError('Expected one sample sheet')
        s,header=candidates[0]; positions=collections.defaultdict(list)
        for i,h in enumerate(header): positions[h].append(i)
        for key in ['Code','SMILES','SMILES_2','Transfection_label','Transfection_label_log2','MW','Ester','Amide']:
            if len(positions[key])!=1: raise ValueError(f'Unexpected column: {key}')
        for key in ['Anhydride','Alcohol','Aldehyde']:
            if len(positions[key])!=2: raise ValueError(f'Expected ID and reagent SMILES columns: {key}')
        samples=[]; products=[]; structures={}
        for rn,r in enumerate(s.iter_rows(min_row=2,values_only=True),2):
            if not any(x is not None for x in r): continue
            get=lambda k,i=0:r[positions[k][i]]
            code=str(get('Code')).strip(); match=re.fullmatch(r'(A[1-8])(T(?:[1-9]|1[0-2]))-(TT(?:[1-9]|1[01]))',code)
            if not match or tuple(get(k) for k in ['Anhydride','Alcohol','Aldehyde'])!=match.groups(): raise ValueError(f'Code / reagent IDs inconsistent at row {rn}')
            a,t,tt=match.groups(); y=float(get('Transfection_label')); ly=float(get('Transfection_label_log2'))
            if not math.isfinite(y) or y<=0 or not math.isfinite(ly) or abs(math.log2(y)-ly)>1e-5: raise ValueError(f'Target mismatch at row {rn}')
            sample=dict(sample_id=code,source_row=rn,anhydride=a,alcohol=t,aldehyde=tt,target_raw=y,target_log2=ly,mw=get('MW'),ester_count=get('Ester'),amide_count=get('Amide'))
            for k in ['Anhydride','Alcohol','Aldehyde']: sample[k.lower()+'_reagent_smiles']=get(k,1)
            for role,field in [('primary','SMILES'),('secondary','SMILES_2')]:
                raw=get(field)
                if raw is None or not str(raw).strip():
                    if role=='primary': raise ValueError(f'Missing primary row {rn}')
                    sample[role+'_structure_id']=''; sample[role+'_smiles_raw']=''; continue
                iso=canonical(str(raw)); m=Chem.MolFromSmiles(iso); sid=digest(iso)
                structures.setdefault(sid,dict(structure_id=sid,smiles=iso,connectivity=Chem.MolToSmiles(m,isomericSmiles=False),heavy_atoms=m.GetNumHeavyAtoms(),total_atoms=Chem.AddHs(m).GetNumAtoms()))
                sample[role+'_structure_id']=sid; sample[role+'_smiles_raw']=raw
                products.append(dict(sample_id=code,role=role,structure_id=sid))
            sample['n_products']=1+bool(sample['secondary_structure_id']); samples.append(sample)
        codes={r['sample_id'] for r in samples}; expected={f'A{a}T{t}-TT{tt}' for a,t,tt in itertools.product(range(1,9),range(1,13),range(1,12))}
        if any(bool(r['secondary_structure_id']) != (r['anhydride'] in ('A6','A7','A8')) for r in samples): raise ValueError('Unexpected secondary product mapping')
        if len(structures)!=1452: raise ValueError('Unexpected exact identity count')
        if len(samples)!=1056 or codes!=expected or len(products)!=1452 or sum(r['n_products']==2 for r in samples)!=396: raise ValueError('Workbook differs from expected 1056/1452/396 design')
        return samples,products,structures
    finally: w.close()

def geometry_qc(m, coords):
    """Broad sanity checks, not experimental validation or energy certification."""
    n=m.GetNumAtoms(); c=np.asarray(coords,dtype=np.float64)
    if c.shape!=(n,3) or not np.isfinite(c).all(): return 'shape_or_nonfinite'
    if np.linalg.matrix_rank(c-c.mean(0),tol=1e-4)<3: return 'not_3d'
    pt=Chem.GetPeriodicTable(); bonded=np.zeros((n,n),dtype=bool)
    for b in m.GetBonds():
        i,j=b.GetBeginAtomIdx(),b.GetEndAtomIdx(); bonded[i,j]=bonded[j,i]=True
        expected=pt.GetRcovalent(m.GetAtomWithIdx(i).GetAtomicNum())+pt.GetRcovalent(m.GetAtomWithIdx(j).GetAtomicNum())
        ratio=np.linalg.norm(c[i]-c[j])/expected
        if not POLICY['bond_ratio_min']<=ratio<=POLICY['bond_ratio_max']: return 'bond_length'
    d2=((c[:,None,:]-c[None,:,:])**2).sum(-1); nonbond=np.triu(~bonded,1)
    if np.any(d2[nonbond]<POLICY['nonbond_min_angstrom']**2): return 'nonbonded_clash'
    # Compare only specified stereo. Unspecified centers may legitimately acquire assignments.
    g=Chem.Mol(m); g.RemoveAllConformers(); conf=Chem.Conformer(n); conf.Set3D(True)
    for i,p in enumerate(c): conf.SetAtomPosition(i,tuple(map(float,p)))
    g.AddConformer(conf,assignId=True)
    try:
        Chem.AssignStereochemistryFrom3D(g,confId=0,replaceExistingTags=True)
        for a in m.GetAtoms():
            tag=a.GetChiralTag()
            if tag!=Chem.ChiralType.CHI_UNSPECIFIED and g.GetAtomWithIdx(a.GetIdx()).GetChiralTag()!=tag: return 'atom_stereo'
        # RDKit uses E/Z or cis/trans. Compare the same stereo reference atoms
        # by direct dihedral geometry, independent of alternative assignment conventions.
        for b in m.GetBonds():
            st=b.GetStereo(); bs=list(b.GetStereoAtoms())
            if st not in (Chem.BondStereo.STEREOE,Chem.BondStereo.STEREOZ,Chem.BondStereo.STEREOCIS,Chem.BondStereo.STEREOTRANS): continue
            if len(bs)!=2: return 'bond_stereo_reference'
            i,j=b.GetBeginAtomIdx(),b.GetEndAtomIdx(); u=c[j]-c[i]; u/=np.linalg.norm(u)
            v=c[bs[0]]-c[i]; w=c[bs[1]]-c[j]; v-=np.dot(v,u)*u; w-=np.dot(w,u)*u
            if np.linalg.norm(v)*np.linalg.norm(w)<1e-8: return 'bond_stereo_degenerate'
            cosine=np.dot(v,w)/(np.linalg.norm(v)*np.linalg.norm(w))
            cis=st in (Chem.BondStereo.STEREOZ,Chem.BondStereo.STEREOCIS)
            if (cis and cosine<0.5) or (not cis and cosine>-0.5): return 'bond_stereo'
    except Exception: return 'stereo_check_error'
    return 'pass'

def save_record(path, row, coords, attempts, source, source_ref):
    path=Path(path); m=Chem.AddHs(Chem.MolFromSmiles(row['smiles'])); atoms=[a.GetSymbol() for a in m.GetAtoms()]
    c=np.asarray(coords,dtype=np.float32).reshape((-1,len(atoms),3))
    meta=dict(structure_id=row['structure_id'],smiles=row['smiles'],source=source,source_ref=source_ref,attempts=attempts,n_valid_3d=len(c),status='3D_READY' if len(c) else 'UNRESOLVED')
    tmp=path.with_suffix('.tmp.npz'); np.savez_compressed(tmp,coordinates=c,atoms=np.array(atoms),metadata=np.array(json.dumps(meta,sort_keys=True))); os.replace(tmp,path)
    return meta

def read_record(path,row,check_geometry=False):
    with np.load(path,allow_pickle=False) as f:
        meta=json.loads(f['metadata'].item()); coords=f['coordinates']; atoms=f['atoms'].tolist()
    m=Chem.AddHs(Chem.MolFromSmiles(row['smiles'])); n=m.GetNumAtoms()
    if meta['structure_id']!=row['structure_id'] or meta['smiles']!=row['smiles'] or atoms!=[a.GetSymbol() for a in m.GetAtoms()] or coords.shape!=(meta['n_valid_3d'],n,3) or not np.isfinite(coords).all(): raise ValueError(f'Corrupt/mismatched cache: {path}')
    if len(coords)>POLICY['target']: raise ValueError('Conformer cap exceeded')
    if check_geometry:
        if any(geometry_qc(m,c)!='pass' for c in coords): raise ValueError(f'Geometry QC failed on re-read: {path}')
        heavy=np.array([a.GetAtomicNum()!=1 for a in m.GetAtoms()])
        if any(aligned_rmsd(a[heavy],b[heavy])<POLICY['rmsd_threshold'] for a,b in itertools.combinations(coords,2)): raise ValueError(f'Duplicate conformers: {path}')
        accepted=[a for a in meta['attempts'] if 'conformer_index' in a]
        if [a['conformer_index'] for a in accepted]!=list(range(len(coords))): raise ValueError('Conformer provenance mismatch')
    return meta

def aligned_rmsd(a,b):
    """Proper-rotation Kabsch RMSD with fixed atom correspondence (not symmetry corrected)."""
    a=np.asarray(a,dtype=np.float64); b=np.asarray(b,dtype=np.float64)
    a=a-a.mean(0); b=b-b.mean(0)
    u,_,vt=np.linalg.svd(a.T@b)
    d=np.eye(3); d[-1,-1]=np.linalg.det(u@vt)
    return float(np.sqrt(np.mean(np.sum((a@u@d@vt-b)**2,axis=1))))


def generate(job):
    row, output, policy=job
    dest=Path(output)/'records'/f"{row['structure_id']}.npz"
    attempts=[]; good=[]
    if row['total_atoms']>policy['atom_limit']:
        return save_record(dest,row,[],[dict(qc='atom_limit')],'unresolved','')
    base=Chem.MolFromSmiles(row['smiles']); heavy=np.array([a.GetAtomicNum()!=1 for a in Chem.AddHs(base).GetAtoms()])
    for i in range(policy['zero_attempts']):
        if len(good)>=policy['target'] or (i>=policy['max_attempts'] and good): break
        seed=policy['seed_start']+i
        explicit=(i%5==4) if i<policy['max_attempts'] else (i%2==1)
        start=time.monotonic(); a=dict(seed=seed,method='explicit_H_random' if explicit else 'heavy_atom_random',round='expansion' if i<policy['max_attempts'] else 'zero_rescue')
        try:
            m=Chem.AddHs(base) if explicit else Chem.Mol(base)
            p=AllChem.ETKDGv3(); p.randomSeed=seed; p.useRandomCoords=True; p.enforceChirality=True; p.numThreads=1
            p.maxIterations=policy['embed_iterations'] if i<policy['max_attempts'] else 4*policy['embed_iterations']
            if hasattr(p,'timeout'): p.timeout=policy['embed_timeout'] if i<policy['max_attempts'] else 2*policy['embed_timeout']
            if hasattr(p,'trackFailures'): p.trackFailures=True
            cid=AllChem.EmbedMolecule(m,p); a['embed_status']=int(cid)
            if hasattr(p,'GetFailureCounts'): a['embedding_failure_counts']=list(p.GetFailureCounts())
            if cid<0: a['qc']='embed_failed'; continue
            if not explicit: m=Chem.AddHs(m,addCoords=True)
            if not AllChem.MMFFHasAllMoleculeParams(m): a['qc']='mmff_missing_parameters'; continue
            status=AllChem.MMFFOptimizeMolecule(m,maxIters=policy['mmff_iters'],confId=cid); a['mmff_status']=int(status)
            c=m.GetConformer(cid).GetPositions().astype(np.float32)
            reason=geometry_qc(m,c); a['qc']=reason if status==0 else f'mmff_not_converged:{reason}'
            if status!=0 or reason!='pass': continue
            distances=[aligned_rmsd(c[heavy],x[heavy]) for x in good]
            a['min_aligned_heavy_rmsd']=min(distances) if distances else None
            if distances and min(distances)<policy['rmsd_threshold']:
                a['qc']='duplicate_rmsd'; continue
            a['conformer_index']=len(good); good.append(c)
        except Exception as e: a['qc']='exception'; a['error']=f'{type(e).__name__}: {e}'
        finally:
            a['seconds']=round(time.monotonic()-start,3); attempts.append(a)
    return save_record(dest,row,good,attempts,'reconstructed' if good else 'unresolved','')

def finalize(out,samples,products,structures,identity,verify=False):
    metas={}; structure_rows=[]; attempt_rows=[]
    for sid,r in structures.items():
        p=out/'records'/f'{sid}.npz'; meta=read_record(p,r,check_geometry=verify) if p.exists() else dict(n_valid_3d=0,status='NOT_RUN',source='pending',attempts=[])
        metas[sid]=meta; structure_rows.append(dict(**r,n_valid_3d=meta['n_valid_3d'],status=meta['status'],source=meta['source'],record_path=str(p.relative_to(out)) if p.exists() else '',record_sha256=filehash(p) if p.exists() else ''))
        for i,a in enumerate(meta['attempts']): attempt_rows.append(dict(structure_id=sid,attempt=i,source=meta['source'],**a))
    sample_rows=[]
    for r in samples:
        p=metas[r['primary_structure_id']]['n_valid_3d']; s=metas[r['secondary_structure_id']]['n_valid_3d'] if r['secondary_structure_id'] else None
        sample_rows.append(dict(**r,primary_n_3d=p,secondary_n_3d=s,all_products_3d_ready=int(p>0 and (s is None or s>0))))
    # These are views, not independent experimental labels.
    by_sample={r['sample_id']:r for r in sample_rows}
    views=[dict(**p,anhydride=by_sample[p['sample_id']]['anhydride'],alcohol=by_sample[p['sample_id']]['alcohol'],aldehyde=by_sample[p['sample_id']]['aldehyde'],target_log2=by_sample[p['sample_id']]['target_log2'],target_raw=by_sample[p['sample_id']]['target_raw'],n_products=by_sample[p['sample_id']]['n_products'],product_loss_weight=1/by_sample[p['sample_id']]['n_products'],n_valid_3d=metas[p['structure_id']]['n_valid_3d'],record_path=f"records/{p['structure_id']}.npz" if (out/'records'/f"{p['structure_id']}.npz").exists() else '') for p in products]
    csvwrite(out/'primary_only.csv',[dict(v,product_loss_weight=1.0) for v in views if v['role']=='primary'])
    csvwrite(out/'all_products.csv',views)
    csvwrite(out/'samples.csv',sample_rows); csvwrite(out/'sample_products.csv',products); csvwrite(out/'structures.csv',structure_rows)
    if attempt_rows: csvwrite(out/'generation_attempts.csv',attempt_rows)
    cov=[]
    for key in ['aldehyde','anhydride','alcohol','n_products']:
        for value in sorted({r[key] for r in sample_rows}):
            rows=[r for r in sample_rows if r[key]==value]; n=sum(r['all_products_3d_ready'] for r in rows)
            cov.append(dict(group_type=key,group=value,total=len(rows),ready=n,unresolved=len(rows)-n,coverage=n/len(rows)))
    # Potency quartiles are descriptive only, never used by recovery decisions.
    ordered=sorted(sample_rows,key=lambda r:(r['target_log2'],r['sample_id']))
    for i,inds in enumerate(np.array_split(np.arange(len(ordered)),4),1):
        if len(inds)==0: continue
        rows=[ordered[j] for j in inds]; n=sum(r['all_products_3d_ready'] for r in rows); cov.append(dict(group_type='potency_rank_quartile',group=i,total=len(rows),ready=n,unresolved=len(rows)-n,coverage=n/len(rows)))
    csvwrite(out/'coverage.csv',cov)
    counts=collections.Counter(r['status'] for r in structure_rows); sources=collections.Counter(r['source'] for r in structure_rows); ready=sum(r['all_products_3d_ready'] for r in sample_rows)
    report=dict(version=VERSION,identity=identity,samples=len(samples),product_references=len(products),unique_structures=len(structures),structure_status=dict(counts),sources=dict(sources),samples_3d_ready=ready,sample_coverage=ready/len(samples),tt3=next(r for r in cov if r['group_type']=='aldehyde' and r['group']=='TT3'),tt8=next(r for r in cov if r['group_type']=='aldehyde' and r['group']=='TT8'),all_attempted=counts['NOT_RUN']==0,all_samples_3d_ready=ready==len(samples),geometry_rechecked=verify)
    report['conformer_distribution']=dict(collections.Counter(r['n_valid_3d'] for r in structure_rows)); report['total_conformers']=sum(r['n_valid_3d'] for r in structure_rows); report['primary_ready']=sum(r['primary_n_3d']>0 for r in sample_rows); report['secondary_ready']=sum((r['secondary_n_3d'] or 0)>0 for r in sample_rows)
    report['table_sha256']={name:filehash(out/name) for name in ('samples.csv','sample_products.csv','structures.csv','coverage.csv','generation_attempts.csv','primary_only.csv','all_products.csv') if (out/name).exists()}
    atomic_json(out/'manifest.json',report); print(json.dumps(report,indent=2),flush=True); return report

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('mode',choices=['inventory','run','audit']); ap.add_argument('--excel',type=Path,required=True); ap.add_argument('--out',type=Path); ap.add_argument('--workers',type=int,default=4); a=ap.parse_args()
    samples,products,structures=load_inventory(a.excel)
    if a.mode=='inventory':
        print(json.dumps(dict(samples=len(samples),products=len(products),unique_structures=len(structures),connectivities=len({r['connectivity'] for r in structures.values()}),max_total_atoms=max(r['total_atoms'] for r in structures.values())),indent=2)); return
    if a.out is None: ap.error('--out required')
    out=a.out.resolve()
    if a.mode=='audit':
        identity=json.loads((out/'build_identity.json').read_text())
        if identity['excel_sha256']!=filehash(a.excel) or identity['script_sha256']!=filehash(Path(__file__)) or identity['rdkit_version']!=rdkit.__version__ or identity['numpy_version']!=np.__version__: raise ValueError('Audit input/environment identity mismatch')
        import fcntl
        with (out/'build.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            prev=json.loads((out/'manifest.json').read_text())
            if prev['identity']!=identity: raise ValueError('Manifest identity mismatch')
            for name,sha in prev['table_sha256'].items():
                if filehash(out/name)!=sha: raise ValueError(f'Table hash mismatch: {name}')
            for r in csvread(out/'structures.csv'):
                if r['record_path'] and filehash(out/r['record_path'])!=r['record_sha256']: raise ValueError('Record hash mismatch')
            report=finalize(out,samples,products,structures,identity,verify=True)
            if not report['all_attempted'] or not report['all_samples_3d_ready']: raise SystemExit(2)
        return
    if a.workers<1: ap.error('positive --workers required')
    if out.name in ('inhouse_representation_v1','inhouse_finetune_v1'): raise ValueError('Use a new output directory; do not overwrite V1')
    if out.exists() and not (out/'build_identity.json').exists() and any(out.iterdir()): raise ValueError('Refusing nonempty output without build identity')
    out.mkdir(parents=True,exist_ok=True); (out/'records').mkdir(exist_ok=True)
    import fcntl
    with (out/'build.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        identity=dict(excel_sha256=filehash(a.excel),script_sha256=filehash(Path(__file__)),rdkit_version=rdkit.__version__,numpy_version=np.__version__,policy=POLICY)
        ip=out/'build_identity.json'
        if ip.exists() and json.loads(ip.read_text())!=identity: raise ValueError('Build identity changed; choose new output directory')
        atomic_json(ip,identity)
        pending=[]
        for sid,r in structures.items():
            p=out/'records'/f'{sid}.npz'
            if p.exists(): read_record(p,r)
            else: pending.append((r,str(out),POLICY))
        print(f'{len(structures)-len(pending)} cached; {len(pending)} pending',flush=True)
        if pending:
            with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:
                futures=[pool.submit(generate,job) for job in pending]
                for i,f in enumerate(cf.as_completed(futures),1):
                    f.result()
                    if i%10==0 or i==len(pending): print(f'Processed {i}/{len(pending)}',flush=True)
        report=finalize(out,samples,products,structures,identity)
        if not report['all_samples_3d_ready']: raise SystemExit(2)
if __name__=='__main__': main()
