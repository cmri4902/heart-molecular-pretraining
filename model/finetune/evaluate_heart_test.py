#!/usr/bin/env python3
"""Locked holdout evaluation of existing HEART CV checkpoints; no fitting."""
import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import finetune_heart as ft

ARMS = ('general', 'model_a', 'model_b')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--dataset', type=Path, default=ft.ROOT/'lipid_library/inhouse_benchmark_v2')
    ap.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--replay-only', action='store_true', help='Verify saved validation predictions; never load test records')
    args = ap.parse_args()
    root, run, repo = (p.resolve(strict=True) for p in (args.dataset, args.run, args.repo))
    ft.require(torch.cuda.is_available(), 'CUDA required')
    if hasattr(torch._C, '_jit_override_can_fuse_on_gpu'):
        torch._C._jit_override_can_fuse_on_gpu(False)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device('cuda:0')
    sys.path.insert(0, str(repo/'model'))
    from unicore.data import Dictionary
    from unimol.models.unimol_contrastive import UniMolModelContrastive
    manifest = json.loads((root/'manifest.json').read_text())
    test_ids = sorted(r['sample_id'] for r in ft.rows(root/'splits/test_ids.csv'))
    ft.require(len(test_ids)==len(set(test_ids))==212, 'Invalid test IDs')
    folds = {i: ft.split_ids(root, i) for i in range(1,6)}
    dev = set(folds[1][0]) | set(folds[1][1])
    ft.require(not dev.intersection(test_ids), 'Test overlap')
    ft.require(sorted(s for _, va, _ in folds.values() for s in va)==sorted(dev), 'Invalid CV coverage')
    out = args.output.resolve()
    ft.require(not out.exists(), f'Output exists: {out}')
    # Verify every checkpoint and its validation membership before any test inference.
    configs = {}
    for arm in ARMS:
        for i in range(1,6):
            d = run/'cv'/arm/f'fold_{i}'
            tr, va, hashes = folds[i]
            cfg = json.loads((d/'run_config.json').read_text())
            done = json.loads((d/'complete.json').read_text())
            ft.require(cfg['split_sha256']==hashes, f'Split mismatch: {d}')
            ft.require(cfg['settings']['arm']==arm and cfg['settings']['fold']==i and not cfg['settings']['smoke'], f'Run identity mismatch: {d}')
            ft.require(cfg['train_samples']==len(tr) and cfg['validation_samples']==len(va), f'Split size mismatch: {d}')
            history = [json.loads(x) for x in (d/'history.jsonl').read_text().splitlines() if x.strip()]
            ft.require(len(history)==done['epochs']==cfg['settings']['epochs'], f'Incomplete run: {d}')
            old = ft.rows(d/'validation_predictions.csv')
            ft.require(sorted(r['sample_id'] for r in old)==va, f'Validation membership mismatch: {d}')
            sig = json.loads((d/'signature.json').read_text())
            ft.require(ft.digest(d/'dict.txt')==sig['dict_sha256'], f'Dictionary mismatch: {d}')
            ft.require((d/'checkpoint_best.pt').is_file(), f'Missing checkpoint: {d}')
            configs[arm,i]=(d,cfg,done,sig,old)
    signatures = [v[3] for v in configs.values()]
    ft.require(all(s==signatures[0] for s in signatures), 'Architecture/preprocessing mismatch')
    out.mkdir(parents=True, exist_ok=False)
    replay = []
    provenance = []
    predictions = {a: [] for a in ARMS}
    actual_ref = None
    test_data = None
    # Replay validation predictions first for ALL checkpoints. Only then open test records.
    def load_model(arm,i):
        d,cfg,done,sig,old=configs[arm,i]
        p=d/'checkpoint_best.pt'
        try: state=torch.load(str(p),map_location='cpu',weights_only=False)
        except TypeError: state=torch.load(str(p),map_location='cpu')
        ft.require(state['signature']==sig and state['split_sha256']==cfg['split_sha256'], f'Checkpoint metadata mismatch: {d}')
        ft.require(state['settings']['arm']==arm and state['settings']['fold']==i, f'Checkpoint identity mismatch: {d}')
        ft.require(np.isclose(state['validation']['rmse'],done['best_validation_rmse'],rtol=0,atol=1e-8), f'Best checkpoint mismatch: {d}')
        dictionary=Dictionary.load(str(d/'dict.txt'))
        dictionary.add_symbol('[MASK]',is_special=True)
        ft.require(len(dictionary)==sig['dict_size'], f'Dictionary size mismatch: {d}')
        native=SimpleNamespace(**state['native_args']); native.mode='infer'
        backbone=UniMolModelContrastive(native,dictionary)
        model=ft.ReactionRegressor(backbone,int(native.encoder_embed_dim),0.)
        model.load_state_dict(state['model'],strict=True)
        model.requires_grad_(False); model.to(device).eval()
        settings=SimpleNamespace(**state['settings'])
        epoch=state['epoch']; del state
        return model,dictionary,sig,settings,epoch
    for arm in ARMS:
        for i in range(1,6):
            d,cfg,done,sig,old=configs[arm,i]
            model,dictionary,sig,settings,epoch=load_model(arm,i)
            va=folds[i][1]
            data=ft.preprocess(ft.load_records(root,set(va)),dictionary,sig)
            score,y,p=ft.validate(model,va,data,dictionary,device,settings,np.random.default_rng(0))
            lookup={r['sample_id']:r for r in old}
            old_y=np.array([float(lookup[s]['actual_log2']) for s in va])
            old_p=np.array([float(lookup[s]['predicted_log2']) for s in va])
            ft.require(np.allclose(y,old_y,rtol=0,atol=1e-6), f'Validation target mismatch: {d}')
            delta=float(np.max(np.abs(np.asarray(p)-old_p)))
            ft.require(delta<=1e-3, f'Validation replay mismatch {d}: max delta={delta}')
            replay.append(dict(arm=arm,fold=i,epoch=epoch,max_abs_delta=delta))
            provenance.append(dict(arm=arm,fold=i,checkpoint=str(d/'checkpoint_best.pt'),sha256=ft.digest(d/'checkpoint_best.pt'),epoch=epoch))
            print(f'REPLAY PASSED {arm} fold {i}: max delta={delta:.6g}',flush=True)
            del model,data; torch.cuda.empty_cache()
    ft.dump(out/'validation_replay.json',replay)
    ft.dump(out/'protocol.json',dict(strategy='equal mean of five CV checkpoint predictions per arm',test_count=212,split_sha256=manifest['split_sha256'],checkpoint_provenance=provenance,replay_only=args.replay_only,training=False))
    if args.replay_only:
        print('ALL VALIDATION REPLAYS PASSED; test records not loaded',flush=True)
        return
    test_data=ft.load_records(root,set(test_ids))
    summary=[]
    for arm in ARMS:
        for i in range(1,6):
            model,dictionary,sig,settings,epoch=load_model(arm,i)
            data=ft.preprocess(test_data,dictionary,sig)
            score,y,p=ft.validate(model,test_ids,data,dictionary,device,settings,np.random.default_rng(0))
            if actual_ref is None: actual_ref=np.asarray(y)
            ft.require(np.array_equal(actual_ref,np.asarray(y)), 'Test target mismatch')
            predictions[arm].append(np.asarray(p))
            summary.append(dict(model=arm,kind='individual_fold',fold=i,**score))
            del model,data; torch.cuda.empty_cache()
        matrix=np.stack(predictions[arm]); pred=matrix.mean(axis=0)
        summary.append(dict(model=arm,kind='ensemble',fold='',**ft.metrics(actual_ref,pred)))
        with (out/f'{arm}_test_predictions.csv').open('w',newline='') as f:
            w=csv.writer(f); w.writerow(['sample_id','actual_log2','predicted_log2','fold_prediction_sd',*[f'fold_{i}_prediction' for i in range(1,6)]])
            w.writerows(zip(test_ids,actual_ref,pred,matrix.std(axis=0,ddof=1),*matrix))
    with (out/'test_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    ft.dump(out/'complete.json',dict(test_count=212,models=list(ARMS),checkpoints=15))
    for row in summary:
        if row['kind']=='ensemble': print(json.dumps(row),flush=True)

if __name__=='__main__': main()
