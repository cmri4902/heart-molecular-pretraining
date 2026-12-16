#!/usr/bin/env python3
"""Isolated in-house extension of the existing frozen HEART evaluator.

Keeps the native criterion, metric reducer and full contrastive batch; slices
only model forward computation to bound pair/GBF tensor memory. No edits to
training modules or evaluate_pretrained.py. Only trusted local data/checkpoints.
"""
import argparse
import copy
import csv
import json
import sys
from pathlib import Path
from types import MethodType

import evaluate_pretrained as base

LIBRARY = Path('/project/yli4/ypan/lipid_library/inhouse_representation_v1')
OUTPUT = Path('/project/yli4/ypan/evaluation/inhouse')
BATCH = 448


def read_sample(root, seed):
    manifest_path = root/'manifest.json'
    m = json.loads(manifest_path.read_text())
    if m.get('complete') is not True or m.get('candidate_count') != 880:
        raise ValueError('Expected complete 880-candidate in-house library')
    d = root/'library'/f'seed{seed}'
    for name, key in [('valid.lmdb','lmdb_sha256'),('records.csv','records_sha256'),('splits.json','splits_sha256')]:
        if base.sha(d/name) != m['samples'][str(seed)][key]:
            raise ValueError(f'In-house sample checksum mismatch: {name}')
    with (d/'records.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    if (len(rows) != BATCH or len({r['connectivity'] for r in rows}) != BATCH
            or [int(r['key']) for r in rows] != list(range(BATCH))
            or any(not 6 <= int(r['n_3d']) <= 10 or int(r['total_atoms']) > 400 for r in rows)):
        raise ValueError('Invalid fixed sample membership/QC')
    return manifest_path, d, rows


def chunked_forward(original, kwargs, chunk, torch):
    """Reassemble the six native outputs before calling native full-batch loss.

    Token logits are concatenated in masked-token order. Norms in the current
    encoder are means of per-view masked means, so weight by view count.
    No slicing or separate calculation of contrastive negatives.
    """
    if 'src_tokens' not in kwargs:
        raise RuntimeError('Expected native model keyword inputs')
    n = kwargs['src_tokens'].shape[0]
    pieces = []
    for start in range(0,n,chunk):
        stop = min(n,start+chunk)
        part = {k: (v[start:stop] if torch.is_tensor(v) and v.ndim and v.shape[0]==n else v)
                for k,v in kwargs.items()}
        result = original(**part)
        if not isinstance(result,(tuple,list)) or len(result)!=6:
            raise RuntimeError('Unexpected HEART forward output contract')
        pieces.append((stop-start,result))
    merged=[]
    for i in range(6):
        values=[p[i] for _,p in pieces]
        if all(v is None for v in values): merged.append(None); continue
        if any(v is None for v in values): raise RuntimeError('Inconsistent forward outputs')
        if i in (3,4):
            if any(v.numel()!=1 for v in values): raise RuntimeError('Norm output is not scalar')
            merged.append(sum(v.float()*count for (count,_),v in zip(pieces,values))/n)
        else:
            merged.append(torch.cat(values,dim=0))
    return tuple(merged)


def retrieval(z, torch, temperature=.1):
    """Float32 diagnostic on the same normalized projection-head embeddings."""
    import torch.nn.functional as F
    z=F.normalize(z.float(),dim=-1)
    n=z.shape[0]
    if n!=2*BATCH: raise RuntimeError('Expected 896 embeddings')
    sim=z@z.T
    idx=torch.arange(n,device=sim.device)
    positive=(idx+BATCH)%n
    pos=sim[idx,positive].clone()
    sim[idx,idx]=-torch.inf
    logits=sim/temperature
    loss=torch.logsumexp(logits,dim=1)-logits[idx,positive]
    sim[idx,positive]=-torch.inf
    # Conservative ties: equal-score negatives rank ahead of the positive.
    rank=1+(sim>=pos[:,None]).sum(dim=1)
    return loss.cpu(),rank.cpu(),pos.cpu()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--max-atoms',type=int,choices=(256,400),default=400)
    ap.add_argument('--sample-seed',type=int,choices=(1,2,3),default=1)
    ap.add_argument('--library',type=Path,default=LIBRARY)
    ap.add_argument('--output-root',type=Path,default=OUTPUT)
    ap.add_argument('--forward-views',type=int,default=16,
                    help='Encoder forward microbatch size, NOT contrastive batch size')
    ap.add_argument('--repo',type=Path,default=Path.cwd())
    cli=ap.parse_args()
    if not 1<=cli.forward_views<=64: ap.error('--forward-views must be 1..64')
    manifest_path,d,rows=read_sample(cli.library.resolve(strict=True),cli.sample_seed)
    lookup={r['smiles']:r for r in rows}
    if len(lookup)!=BATCH: raise RuntimeError('Duplicate sample SMILES')
    old_prepare=base.prepare_args
    old_check=base.check_architecture
    old_evaluate=base.evaluate
    trained_limit=None

    def prepare(raw,args_cli,out,subset):
        nonlocal trained_limit
        # Use the existing general path to skip the LNPDB source-specific path
        # check, then explicitly switch ONLY the validation reader's inputs.
        proxy=copy.copy(args_cli); proxy.dataset='general'
        args,manifest=old_prepare(raw,proxy,out,subset)
        trained_limit=getattr(args,'max_atoms',None)
        if trained_limit!=256: raise ValueError(f'Expected original atom limit 256, got {trained_limit}')
        seq=getattr(args,'max_seq_len',512)
        if seq<cli.max_atoms+2:
            raise ValueError(f'Checkpoint max_seq_len={seq} cannot fit requested atoms plus BOS/EOS')
        args.max_atoms=cli.max_atoms
        args.lnpdb_splits=str(d/'splits.json')
        args.lnpdb_3d_view=None  # records already contain only real 3D conformers
        args.lnpdb_lmdb=None
        manifest.update(inhouse={'manifest':str(manifest_path),'sha256':base.sha(manifest_path),
            'sample_seed':cli.sample_seed,'sample_splits':str(d/'splits.json'),
            'sample_lmdb_sha256':base.sha(d/'valid.lmdb'), 'sample_records_sha256':base.sha(d/'records.csv'),
            'internal_reader_alias':'valid_lnpdb (in-house evaluation data, not LNPDB)',
            'training_atom_limit':trained_limit,'evaluation_atom_limit':cli.max_atoms,
            'encoder_forward_views':cli.forward_views,'contrastive_batch_molecules':BATCH,
            'hydrogen_policy':'unchanged checkpoint preprocessing'})
        return args,manifest

    def check(stored,reference,models):
        # The only intended architecture-check exception is the input crop cap.
        # Compare actual checkpoint architecture against the original cap.
        original_reference=base.namespace(reference)
        original_reference.max_atoms=trained_limit
        old_check(stored,original_reference,models)

    def evaluate(label,path,common,subset,expected_n,out,torch,utils,tasks,models,metrics,Trainer,previous):
        molecule_rows=[]
        class InhouseTrainer(Trainer):
            def valid_step(self,sample,*args,**kwargs):
                model=self.model
                original=model.forward
                existing=model.__dict__.get('forward')
                had='forward' in model.__dict__
                captured=[]
                def forward(this,*pos,**kw):
                    if pos: raise RuntimeError('Unexpected positional native model inputs')
                    if this.training or torch.is_grad_enabled():
                        raise RuntimeError('In-house forward requires eval/no_grad')
                    result=chunked_forward(original,kw,cli.forward_views,torch)
                    captured.append(result[-1].detach().float().cpu())
                    return result
                model.forward=MethodType(forward,model)
                try:
                    result=super().valid_step(sample,*args,**kwargs)
                finally:
                    if had: model.forward=existing
                    else: del model.forward
                if len(captured)!=1: raise RuntimeError('Expected one complete native forward')
                names=list(sample['target']['smi_name'])
                if len(names)!=2*BATCH or names[:BATCH]!=names[BATCH:] or set(names[:BATCH])!=set(lookup):
                    raise RuntimeError('Expected one complete 448-molecule batch with paired SMILES')
                pad=model.padding_idx
                sizes=sample['net_input']['src_tokens'].ne(pad).sum(dim=1).cpu().tolist()
                if sizes[:BATCH]!=sizes[BATCH:]: raise RuntimeError('View atom count mismatch')
                # In the current loader RDKit AddHs places hydrogens at the end.
                # Preserve actual task policy; verify no unexpected truncation.
                a=model.args
                remove=bool(getattr(a,'remove_hydrogen',False) or getattr(a,'remove_polar_hydrogen',False))
                loss,rank,pos=retrieval(captured[0],torch)
                for i,smi in enumerate(names[:BATCH]):
                    row=lookup[smi]
                    pre=int(row['heavy_atoms'] if remove else row['total_atoms'])
                    expected=min(pre,cli.max_atoms)
                    actual=sizes[i]-2
                    if actual!=expected: raise RuntimeError(f'Unexpected atom count for {row["code"]}: {actual} vs {expected}')
                    j=i+BATCH
                    molecule_rows.append(dict(model=label,sample_seed=cli.sample_seed,atom_limit=cli.max_atoms,
                        molecule_id=row['molecule_id'],code=row['code'],anhydride=row['anhydride'],
                        total_atoms=row['total_atoms'],heavy_atoms=row['heavy_atoms'],n_3d=row['n_3d'],
                        effective_atoms_before_crop=pre,model_input_atoms=actual,cropped_atoms=pre-actual,
                        diagnostic_contrastive_loss=float((loss[i]+loss[j])/2),
                        positive_cosine=float((pos[i]+pos[j])/2),rank_view1=int(rank[i]),rank_view2=int(rank[j]),
                        top1=float(((rank[i]==1).float()+(rank[j]==1).float())/2),
                        top5=float(((rank[i]<=5).float()+(rank[j]<=5).float())/2),
                        mrr=float((1/rank[i].float()+1/rank[j].float())/2)))
                return result
        result,identity=old_evaluate(label,path,common,subset,expected_n,out,torch,utils,tasks,models,metrics,InhouseTrainer,previous)
        if len(identity)!=1 or identity[0]['molecules']!=BATCH or len(molecule_rows)!=BATCH:
            raise RuntimeError('Expected exactly one full 448-molecule contrastive batch')
        with (out/f'{label}_per_molecule.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(molecule_rows[0]));w.writeheader();w.writerows(molecule_rows)
        summary={k:sum(r[k] for r in molecule_rows)/BATCH for k in ['diagnostic_contrastive_loss','positive_cosine','top1','top5','mrr']}
        summary.update(native_contrastive_loss=result['contrastive_loss'],
                       cropped_molecules=sum(r['cropped_atoms']>0 for r in molecule_rows),
                       min_input_atoms=min(r['model_input_atoms'] for r in molecule_rows),
                       max_input_atoms=max(r['model_input_atoms'] for r in molecule_rows),
                       note='Diagnostic NT-Xent uses float32 cosine; native loss uses original criterion precision.')
        base.write_json(out/f'{label}_retrieval.json',summary)
        return result,identity

    # All adaptations are isolated to this process. The previous evaluator file
    # and original repository training modules are never modified.
    base.DATASETS=dict(base.DATASETS,inhouse=('valid_lnpdb',BATCH))
    base.prepare_args=prepare; base.check_architecture=check; base.evaluate=evaluate
    out=cli.output_root/f'atoms{cli.max_atoms}'/f'seed{cli.sample_seed}'
    sys.argv=[sys.argv[0],'--dataset','inhouse','--repo',str(cli.repo),'--output',str(out),'--loss-protocol','original']
    base.main()

if __name__=='__main__': main()
