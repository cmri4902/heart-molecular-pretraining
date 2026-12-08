#!/usr/bin/env python3
"""Selective recovery of LNPDB zero-3D records. Never changes existing library or training.
Run on HPC in heart_gpu. Commands: prepare, submit, report (shard is internal).
"""
import argparse, csv, hashlib, importlib.util, json, os, shlex, subprocess, sys
from pathlib import Path
from collections import Counter

ROOT=Path('/project/yli4/ypan/lipid_library/lnpdb_heart')
REPO=Path.home()/'heart_liver/model_train/heart-molecular-pretraining'
DICT=Path('/project/yli4/ypan/UniMolReference/ligand_data/ligands/dict.txt')
OLD=ROOT/'lmdb_full'
PREP=ROOT/'prepared/lnpdb_unique_prepared.csv'
OUT=ROOT/'recovery_round1_seed15_try50'
SHARDS=16
SEED=15
TRIES=50
EXPECTED_PREP='f54d766e7e4fc29196aa6e317e780d169a7d48c52b4a8abd7c655f9bcfbfa6e3'
EXPECTED_ADAPTER='38145c4849224161c49f91588786be9c4c003052bee13e25b396c28d29d147ea'
EXPECTED_CONF='748b44131b1fe61736f734a739c817c7417964eb9c5fa4045b2c0c77b1fde902'
ADAPTER=REPO/'model/pretrain/lipid_library/lnpdb_to_heart.py'
CONF=ADAPTER.with_name('conformers.py')

def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''): h.update(b)
    return h.hexdigest()
def read(p): return json.loads(p.read_text())
def rows(p):
    with p.open(newline='') as f: return list(csv.DictReader(f))
def write_rows(p,rr,fields):
    with p.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader();w.writerows(rr)
def write_json(p,d):
    with p.open('x') as f: json.dump(d,f,indent=2,sort_keys=True);f.write('\n')
def source_check():
    require(sha(ADAPTER)==EXPECTED_ADAPTER,'HPC adapter differs from reviewed ZIP; stop and inspect, do not bypass.')
    require(sha(CONF)==EXPECTED_CONF,'HPC conformers.py differs from reviewed ZIP; stop and inspect.')
    require(sha(PREP)==EXPECTED_PREP,'Prepared CSV differs from verified historical input.')
    require(sha(DICT)==read(ROOT/'prepared/preparation_report.json')['vocabulary_sha256'],'Dictionary mismatch')
def load_adapter():
    spec=importlib.util.spec_from_file_location('lnpdb_original_adapter',ADAPTER)
    a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a);return a

def prepare():
    source_check()
    prepared=rows(PREP); expected={r['molecule_id']:r for r in prepared}
    require(len(expected)==len(prepared)==12830,'Prepared count/identity mismatch')
    split_meta=read(OLD/'splits.json')
    require(split_meta['complete'] and not split_meta['smoke'],'Original library not full')
    retained={}
    for s in ('train','valid'):
        require(len(split_meta[s])==16,'Original shard count mismatch')
        for rel in split_meta[s]:
            lp=OLD/rel; require(lp.resolve().is_relative_to(OLD.resolve()),'Unexpected original shard path')
            receipt=read(lp.parent/'receipt.json')
            desc=next(x for x in receipt['lmdbs'] if x['path']==rel and x['split']==s)
            require(receipt['source_prepared_sha256']==EXPECTED_PREP and sha(lp)==desc['sha256'],'Original provenance mismatch: '+rel)
            rr=rows(lp.parent/(s+'_records.csv'))
            require(len(rr)==desc['n_records'],'Original count mismatch: '+rel)
            for r in rr:
                i=r['molecule_id']; require(i not in retained and i in expected,'Duplicate/unknown identity')
                require((r['smiles'],s)==(expected[i]['smiles'],expected[i]['split']),'Original identity/split mismatch')
                require(1<=int(r['n_3d_success'])<=10,'Original 3D accounting mismatch')
                retained[i]=s
    require(len(retained)==10844 and Counter(retained.values())=={'train':10311,'valid':533},'Unexpected original retained counts')
    failed=[r for r in prepared if r['molecule_id'] not in retained]
    oversized=[r for r in failed if int(r['n_atoms_with_h'])>400]
    retry=[r for r in failed if int(r['n_atoms_with_h'])<=400]
    require((len(failed),len(oversized),len(retry))==(1986,210,1776),'Failure counts differ; inspect before submitting')
    OUT.mkdir(exist_ok=False); (OUT/'logs').mkdir(); (OUT/'lmdb').mkdir()
    for name,rr in [('failed_all.csv',failed),('excluded_over400.csv',oversized),('retry_prepared.csv',retry)]:
        write_rows(OUT/name,rr,list(prepared[0]))
    meta={'original_prepared_sha256':EXPECTED_PREP,'original_splits_sha256':sha(OLD/'splits.json'),'retry_sha256':sha(OUT/'retry_prepared.csv'),'adapter_sha256':sha(ADAPTER),'conformers_sha256':sha(CONF),'seed_start':SEED,'max_try':TRIES,'n_shards':SHARDS,'original_retained':len(retained),'oversized_excluded':len(oversized),'retry_count':len(retry),'retry_by_split':dict(Counter(r['split'] for r in retry))}
    write_json(OUT/'plan.json',meta);print(json.dumps(meta,indent=2)); print('Prepared:',OUT)

def check_plan():
    source_check(); p=read(OUT/'plan.json')
    require(p['retry_sha256']==sha(OUT/'retry_prepared.csv') and p['original_splits_sha256']==sha(OLD/'splits.json'),'Input changed since prepare')
    require((p['seed_start'],p['max_try'],p['n_shards'])==(SEED,TRIES,SHARDS),'Plan settings changed')
    return p

def submit(args):
    check_plan(); require(not (OUT/'submission.json').exists(),'Already submitted; inspect existing job, do not duplicate')
    require(not list((OUT/'lmdb').glob('shard-*')),'Existing shard outputs; refuse duplicate run')
    partition=args.partition; qos=args.qos
    if not partition:
        txt=subprocess.check_output(['sacct','-X','-n','-P','-j','1014430','--format=Partition,QOS'],text=True)
        pairs={tuple(x.strip().split('|')[:2]) for x in txt.splitlines() if x.strip() and x.strip().split('|')[0]}
        require(len(pairs)==1,'Cannot identify original partition uniquely. Supply --partition and optional --qos.')
        partition,oldq=next(iter(pairs));qos=qos or oldq
    cmd=['sbatch','--parsable','--job-name=HEART_LNPDB_retry','--array=0-15','--cpus-per-task=2','--mem=8G','--time=1-12:00:00','--partition='+partition,'--output='+str(OUT/'logs/%A_%a.out'),'--error='+str(OUT/'logs/%A_%a.err')]
    if qos and qos.lower() not in ('none','n/a','unknown'):cmd+=['--qos='+qos]
    cmd+=['--wrap='+shlex.join([sys.executable,str(Path(__file__).resolve()),'shard'])]
    print('Submitting:',shlex.join(cmd),flush=True)
    job=subprocess.check_output(cmd,text=True).strip();write_json(OUT/'submission.json',{'job_id':job,'command':cmd});print('Submitted:',job)

def shard():
    p=check_plan(); sid=int(os.environ['SLURM_ARRAY_TASK_ID']);require(0<=sid<SHARDS,'Invalid shard')
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
    a=load_adapter(); base=a.add_repo
    def add_repo_with_new_seed(repo):
        gen,twod,policy=base(repo)
        def retry_gen(*args,**kwargs):
            require(kwargs.get('seed_start')==0 and kwargs.get('max_try')==TRIES,'Unexpected builder call')
            kwargs['seed_start']=SEED
            return gen(*args,**kwargs)
        return retry_gen,twod,policy
    a.add_repo=add_repo_with_new_seed
    opts=argparse.Namespace(repo=str(REPO),prepared=str(OUT/'retry_prepared.csv'),dict_path=str(DICT),out=str(OUT/'lmdb'),shard_id=sid,num_shards=SHARDS,limit=None,map_size_gb=4,max_atoms=256,max_try=TRIES,min_3d=1,min_distinct_3d=1)
    receipt=a.build(opts)
    write_json(OUT/'lmdb'/f'shard-{sid:05d}'/'recovery_provenance.json',{'seed_start':SEED,'max_try':TRIES,'plan_sha256':sha(OUT/'plan.json'),'receipt_sha256':sha(OUT/'lmdb'/f'shard-{sid:05d}'/'receipt.json')})
    print('Recovery shard complete:',sid,flush=True)

def report():
    p=check_plan();a=load_adapter();a.add_repo(str(REPO))
    from lipid_library.validate_lmdb import check_lmdb
    vocab=a.dictionary_symbols(str(DICT)); retry=rows(OUT/'retry_prepared.csv');expected={r['molecule_id']:r for r in retry};got={};bad=Counter(); geom=Counter(); output=[]
    for sid in range(SHARDS):
        d=OUT/'lmdb'/f'shard-{sid:05d}'; rp=d/'receipt.json'; prov=read(d/'recovery_provenance.json');r=read(rp)
        require(prov['receipt_sha256']==sha(rp) and prov['plan_sha256']==sha(OUT/'plan.json') and prov['seed_start']==SEED and prov['max_try']==TRIES,'Recovery provenance mismatch')
        require(r['source_prepared_sha256']==p['retry_sha256'] and r['shard_id']==sid and r['num_shards']==SHARDS and not r['smoke'],'Recovery receipt mismatch')
        require(r['n_input_rows']==sum(int(i,16)%SHARDS==sid for i in expected) and r['n_written']+r['n_skipped']==r['n_input_rows'],'Recovery accounting mismatch')
        require(sum(x['n_records'] for x in r['lmdbs'])==r['n_written'],'Recovery count mismatch')
        bad.update(r['skip_reasons']);geom.update(r['geometry'])
        for desc in r['lmdbs']:
            s=desc['split'];lp=OUT/'lmdb'/desc['path'];require(lp.parent==d and sha(lp)==desc['sha256'],'Recovery LMDB mismatch')
            rr=rows(d/(s+'_records.csv'));require(len(rr)==desc['n_records'],'Recovery records count mismatch')
            if not rr:continue # no accepted records in this shard/split; not a usable training shard
            qc=check_lmdb(str(lp),dict_symbols=vocab,check_all=True,max_atoms=256,expect_slots=10,only_polar=0)
            require(not qc['problems'] and qc['n_records']==len(rr),'Recovery LMDB validation failed: '+str(qc))
            require({int(x['key']) for x in rr}==set(range(len(rr))),'Noncontiguous keys')
            for x in rr:
                i=x['molecule_id'];require(i in expected and i not in got and int(i,16)%SHARDS==sid,'Unexpected recovery identity')
                require((x['smiles'],s)==(expected[i]['smiles'],expected[i]['split']),'Recovery identity/split mismatch')
                require(1<=int(x['n_distinct_3d'])<=int(x['n_3d_success'])<=10 and int(x['n_3d_success'])+int(x['n_2d_filled'])==10,'Recovery slot counts invalid')
                got[i]=s;output.append({'split':s,'lmdb':desc['path'],**x})
    remain=[r for r in retry if r['molecule_id'] not in got]
    require(sum(bad.values())==len(remain),'Skipped reason totals mismatch')
    result={'status':'RECOVERY_VERIFIED_NOT_TRAINING_READY','retried':len(retry),'recovered':len(got),'recovered_by_split':dict(Counter(got.values())),'still_failed':len(remain),'excluded_over400':210,'combined_retained':10844+len(got),'combined_exclusion_fraction':(210+len(remain))/12830,'recovery_geometry':dict(geom),'remaining_failure_reasons':dict(bad),'original_library_unchanged':True,'holdout_and_combined_readiness':'NOT CERTIFIED; no integration performed'}
    if output:write_rows(OUT/'recovered_records.csv',output,list(output[0]))
    write_rows(OUT/'still_failed.csv',remain,list(retry[0]));write_json(OUT/'recovery_summary.json',result);print(json.dumps(result,indent=2));print('Report:',OUT/'recovery_summary.json')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['prepare','submit','shard','report']);ap.add_argument('--partition');ap.add_argument('--qos');args=ap.parse_args()
    if args.command=='submit':submit(args)
    else:globals()[args.command]()
