#!/usr/bin/env python3
"""HEART reaction-level supervised CV. Local trusted data/checkpoints only.
Run from model/finetune inside the HEART repo. Never opens held-out molecular
records for training or validation. No external tracking or upload.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path('/project/yli4/ypan')
RUNS = ROOT / 'runs/h200'
CHECKPOINTS = {
    'general': RUNS / 'full/heart-h200-b448-v1/checkpoint_best.pt',
    'model_a': RUNS / 'CMRI_model/arms/CMRI_model-continual-ugi-v2/checkpoint_best.pt',
    'model_b': RUNS / 'CMRI_model/arms/CMRI_model-continual-ugi-lnpdb-v2-ckpt-gbf-v2/checkpoint_best.pt',
}


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def rows(p):
    with p.open(newline='') as f:
        return list(csv.DictReader(f))


def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def dump(p, value):
    p.write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + '\n')


def load_checkpoint(p):
    try:
        state = torch.load(str(p), map_location='cpu', weights_only=False)
    except TypeError:
        state = torch.load(str(p), map_location='cpu')
    require(isinstance(state, dict) and {'args', 'model'} <= state.keys(), 'Expected full Uni-Core checkpoint')
    return state


def split_ids(root, fold):
    m = json.loads((root / 'manifest.json').read_text())
    require(m['cv_scope'] == 'development_only' and m['stratification'] is None, 'Wrong split protocol')
    require(m['sample_count'] == 1056 and m['development_count'] == 844 and m['test_count'] == 212, 'Wrong split sizes')
    for name, sha in m['split_sha256'].items():
        require(digest(root / 'splits' / name) == sha, f'Split changed: {name}')
    def get_ids(name):
        rr = [r['sample_id'] for r in rows(root / 'splits' / name)]
        require(len(rr) == len(set(rr)), f'Duplicate IDs: {name}')
        return set(rr)
    dev, test = get_ids('train_ids.csv'), get_ids('test_ids.csv')
    require(len(dev) == 844 and len(test) == 212 and not dev & test, 'Invalid holdout')
    r = rows(root / 'splits' / f'fold_{fold:02d}.csv')
    require(len(r) == len(dev) and {x['sample_id'] for x in r} == dev, 'Invalid fold membership')
    require(all(x['split'] in {'train', 'validation'} for x in r), 'Unexpected split')
    tr = sorted(x['sample_id'] for x in r if x['split'] == 'train')
    va = sorted(x['sample_id'] for x in r if x['split'] == 'validation')
    require(not set(tr) & set(va), 'Overlapping fold')
    return tr, va, m['split_sha256']


def load_records(root, selected):
    import lmdb
    import pickle
    samples = {r['sample_id']: r for r in rows(root / 'sample_index.csv') if r['sample_id'] in selected}
    require(set(samples) == set(selected), 'Missing sample IDs')
    groups = defaultdict(list)
    envs = {}
    try:
        for r in rows(root / 'product_index.csv'):
            sid = r['sample_id']
            if sid not in selected:
                continue
            shard = (root / r['shard']).resolve(strict=True)
            require(shard.is_relative_to(root.resolve()), 'Invalid shard path')
            if shard not in envs:
                envs[shard] = lmdb.open(str(shard), subdir=False, readonly=True, lock=False, readahead=False)
            with envs[shard].begin() as txn:
                value = txn.get(r['key'].encode('ascii'))
            require(value is not None, 'Missing molecular record')
            item = pickle.loads(value)  # trusted records written by preparation script
            require(item['sample_id'] == sid and item['structure_id'] == r['structure_id'], 'Index/record mismatch')
            require(item['target_scope'] == 'reaction', 'Unexpected target scope')
            require(math.isclose(float(item['product_weight']), float(r['product_weight'])), 'Weight mismatch')
            require(math.isclose(float(item['target_log2']), float(samples[sid]['target_log2'])), 'Target mismatch')
            atoms = np.asarray(item['atoms'], dtype=str)
            coord = np.asarray(item['coordinates'], dtype=np.float32)
            require(coord.shape == (10, len(atoms), 3) and np.isfinite(coord).all(), 'Invalid coordinates')
            groups[sid].append((r['role'], float(r['product_weight']), atoms, coord))
    finally:
        for env in envs.values():
            env.close()
    data = {}
    for sid, row in samples.items():
        p = sorted(groups[sid], key=lambda x: x[0] != 'primary')
        require([x[0] for x in p] in (['primary'], ['primary', 'secondary']), 'Invalid product roles')
        require(len(p) == int(row['n_products']), 'Product count mismatch')
        require(all(math.isclose(x[1], 1 / len(p)) for x in p), 'Unexpected product weights')
        y = float(row['target_log2'])
        require(math.isfinite(y), 'Invalid sample target')
        data[sid] = (y, p)
    return data


def build_backbone(repo, checkpoint, max_atoms):
    # Source contract: model/unimol/models/unimol_contrastive.py
    sys.path.insert(0, str(repo / 'model'))
    from unicore.data import Dictionary
    from unimol.models.unimol_contrastive import UniMolModelContrastive
    state = load_checkpoint(checkpoint)
    args = SimpleNamespace(**(state['args'] if isinstance(state['args'], dict) else vars(state['args'])))
    require(str(args.arch) in ('unimol_contrastive', 'unimol_contrastive_base'), f'Unsupported architecture {args.arch}')
    dictionary_path = Path(args.data) / args.dict_name
    require(dictionary_path.is_file(), f'Checkpoint dictionary not found: {dictionary_path}')
    dictionary = Dictionary.load(str(dictionary_path))
    dictionary.add_symbol('[MASK]', is_special=True)
    # Match native task constructor's hydrogen policy, not LUMI's assumed defaults.
    only_polar = int(args.only_polar)
    remove_h = bool(getattr(args, 'remove_hydrogen', False)) or only_polar == 0
    remove_polar_h = bool(getattr(args, 'remove_polar_hydrogen', False))
    if only_polar > 0:
        remove_polar_h = True
    elif only_polar < 0:
        remove_polar_h = False
    trained_cap = int(args.max_atoms)
    cap = trained_cap if max_atoms is None else max_atoms
    require(0 < cap and cap + 2 <= int(args.max_seq_len), 'Invalid atom cap')
    # Infer controls return contract only; model.train() still enables gradients/dropout.
    args.mode = 'infer'
    backbone = UniMolModelContrastive(args, dictionary)
    backbone.load_state_dict(state['model'], strict=True)
    del state
    # Freeze only unused pretraining heads. Encoder, embeddings and GBF remain trainable.
    for name in ('lm_head', 'dist_head', 'pair2coord_proj', 'proj_head', 'classification_heads'):
        module = getattr(backbone, name, None)
        if module is not None:
            module.requires_grad_(False)
    signature = {k: getattr(args, k, None) for k in (
        'arch', 'encoder_layers', 'encoder_embed_dim', 'encoder_ffn_embed_dim',
        'encoder_attention_heads', 'activation_fn', 'post_ln', 'max_seq_len',
        'dropout', 'emb_dropout', 'attention_dropout', 'activation_dropout',
        'delta_pair_repr_norm_loss')}
    # The numerical weight of the pretraining norm objective is irrelevant; its sign controls architecture.
    signature['delta_pair_repr_norm_loss'] = float(signature['delta_pair_repr_norm_loss']) < 0
    signature.update(dict_sha256=digest(dictionary_path), dict_size=len(dictionary),
                     trained_cap=trained_cap, effective_cap=cap, remove_h=remove_h,
                     remove_polar_h=remove_polar_h)
    return backbone, dictionary, args, dictionary_path, signature


def preprocess(data, dictionary, signature):
    out = {}
    max_seen = 0
    for sid, (y, products) in data.items():
        pp = []
        for _, weight, atoms, coords in products:
            if signature['remove_h']:
                mask = atoms != 'H'
                atoms, coords = atoms[mask], coords[:, mask]
            elif signature['remove_polar_h']:
                # Native RemoveHydrogenDataset removes trailing H atoms only.
                n = len(atoms)
                while n and atoms[n-1] == 'H':
                    n -= 1
                atoms, coords = atoms[:n], coords[:, :n]
            require(len(atoms) > 0, 'No atoms after hydrogen filtering')
            max_seen = max(max_seen, len(atoms))
            require(len(atoms) <= signature['effective_cap'],
                    f'Atom count {len(atoms)} exceeds cap {signature["effective_cap"]}; no silent crop. Review common --max-atoms.')
            ids = [dictionary.index(str(a)) for a in atoms]
            require(all(i != dictionary.unk() for i in ids), 'Unknown atom token in dictionary')
            tokens = torch.tensor([dictionary.bos(), *ids, dictionary.eos()], dtype=torch.long)
            coords = coords - coords.mean(axis=1, keepdims=True)
            coords = np.pad(coords, ((0, 0), (1, 1), (0, 0)))
            pp.append((weight, tokens, torch.from_numpy(coords)))
        out[sid] = (y, pp)
    print(f'Largest effective molecule in development partition: {max_seen}', flush=True)
    return out


class ReactionRegressor(nn.Module):
    def __init__(self, backbone, dim, mean):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))
        # Train-only label mean initializes intercept; no target scaling.
        nn.init.constant_(self.head[-1].bias, mean)

    def forward(self, **inputs):
        result = self.backbone(features_only=True, **inputs)
        require(isinstance(result, (tuple, list)) and len(result) == 2, 'Expected infer encoder output')
        return self.head(result[0][:, 0, :]).squeeze(-1)


def identity(x):
    return x


def views_for(ids, data, training, rng):
    result = []
    for i, sid in enumerate(ids):
        _, products = data[sid]
        for w, token, coords in products:
            chosen = [int(rng.integers(len(coords)))] if training else range(len(coords))
            for c in chosen:
                result.append((i, w / len(chosen), token, coords[c]))
    return result


def collate_views(views, dictionary, device):
    n = max(len(v[2]) for v in views)
    # No chemical crop; right-pad to a common sequence length.
    b = len(views)
    token = torch.full((b, n), dictionary.pad(), dtype=torch.long)
    coord = torch.zeros((b, n, 3), dtype=torch.float32)
    dist = torch.zeros((b, n, n), dtype=torch.float32)
    edges = torch.zeros((b, n, n), dtype=torch.long)
    for i, (_, _, t, c) in enumerate(views):
        l = len(t)
        token[i, :l], coord[i, :l] = t, c
        dist[i, :l, :l] = torch.linalg.vector_norm(c[:, None, :] - c[None, :, :], dim=-1)
        edges[i, :l, :l] = t[:, None] * len(dictionary) + t[None, :]
    return {k: v.to(device) for k, v in dict(src_tokens=token, src_coord=coord, src_distance=dist, src_edge_type=edges).items()}


def predict_batch(model, ids, data, dictionary, device, rng, training, view_batch):
    views = views_for(ids, data, training, rng)
    weight_sums = np.bincount([v[0] for v in views], weights=[v[1] for v in views], minlength=len(ids))
    require(np.allclose(weight_sums, 1), 'Reaction weights do not sum to 1')
    predictions = torch.zeros(len(ids), device=device, dtype=torch.float32)
    for start in range(0, len(views), view_batch):
        part = views[start:start+view_batch]
        p = model(**collate_views(part, dictionary, device)).float()
        idx = torch.tensor([v[0] for v in part], device=device)
        w = torch.tensor([v[1] for v in part], device=device, dtype=torch.float32)
        predictions = predictions.index_add(0, idx, p * w)
    target = torch.tensor([data[s][0] for s in ids], device=device, dtype=torch.float32)
    require(torch.isfinite(predictions).all().item(), 'Nonfinite prediction')
    return predictions, target


def metrics(y, p):
    from scipy.stats import spearmanr
    def finite(x):
        return float(x) if np.isfinite(x) else None
    def pearson(a, b):
        return finite(np.corrcoef(a, b)[0, 1]) if len(a) > 1 and np.std(a) > 0 and np.std(b) > 0 else None
    top = np.argsort(y, kind='stable')[-math.ceil(len(y)/4):]
    return {'rmse': float(np.sqrt(np.mean((p-y)**2))), 'mae': float(np.mean(np.abs(p-y))),
            'pearson': pearson(y,p), 'spearman': finite(spearmanr(y,p)[0]) if len(y)>1 else None,
            'top25_pearson': pearson(y[top],p[top])}


@torch.no_grad()
def validate(model, ids, data, dictionary, device, args, rng):
    model.eval()
    actual, pred = [], []
    for start in range(0, len(ids), args.batch_size):
        batch = ids[start:start+args.batch_size]
        p, y = predict_batch(model, batch, data, dictionary, device, rng, False, args.view_batch)
        actual.extend(y.cpu().tolist()); pred.extend(p.cpu().tolist())
    return metrics(np.asarray(actual), np.asarray(pred)), actual, pred


def save_best(out, model, epoch, args, signature, native_args, score, split_hash, ids, actual, pred):
    tmp = out / 'checkpoint_best.pt.tmp'
    torch.save({'model': model.state_dict(), 'epoch': epoch, 'validation': score,
                'native_args': vars(native_args), 'settings': vars(args),
                'signature': signature, 'split_sha256': split_hash}, tmp)
    tmp.replace(out / 'checkpoint_best.pt')
    with (out / 'validation_predictions.csv').open('w', newline='') as f:
        w = csv.writer(f); w.writerow(['sample_id','actual_log2','predicted_log2']); w.writerows(zip(ids, actual, pred))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument('--dataset', type=Path, default=ROOT/'lipid_library/inhouse_benchmark_v2')
    ap.add_argument('--arm', choices=CHECKPOINTS, required=True)
    ap.add_argument('--checkpoint', type=Path)
    ap.add_argument('--fold', type=int, choices=range(1,6), required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--epochs', type=int, default=32)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--accumulation', type=int, default=4)
    ap.add_argument('--view-batch', type=int, default=8)
    ap.add_argument('--lr', type=float, default=3e-5)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--max-atoms', type=int)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    require(min(args.epochs,args.batch_size,args.accumulation,args.view_batch)>0 and args.lr>0, 'Invalid training settings')
    require(torch.cuda.is_available(), 'CUDA GPU required; submit via Slurm')
    # Disable old GPU JIT fusion, as the existing Model B task does.
    if hasattr(torch._C, '_jit_override_can_fuse_on_gpu'):
        torch._C._jit_override_can_fuse_on_gpu(False)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device('cuda:0')
    seed = args.seed + args.fold
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    checkpoint = (args.checkpoint or CHECKPOINTS[args.arm]).resolve(strict=True)
    args.repo = args.repo.resolve(strict=True)
    args.dataset = args.dataset.resolve(strict=True)
    tr, va, split_hash = split_ids(args.dataset, args.fold)
    data = load_records(args.dataset, set(tr) | set(va))
    backbone, dictionary, native_args, dict_path, signature = build_backbone(args.repo, checkpoint, args.max_atoms)
    data = preprocess(data, dictionary, signature)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    model = ReactionRegressor(backbone, int(native_args.encoder_embed_dim), float(np.mean([data[s][0] for s in tr]))).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(.9,.99), eps=1e-6, weight_decay=.01)
    # All runs start independently from original checkpoint. Seed is shared across arms per fold.
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(dict_path, out/'dict.txt')
    dump(out/'signature.json', signature)
    try:
        commit = subprocess.check_output(['git','-C',str(args.repo),'rev-parse','HEAD'],text=True).strip()
    except Exception:
        commit = None
    dump(out/'run_config.json', {'settings':vars(args), 'pretrained_checkpoint':str(checkpoint),
         'checkpoint_sha256':digest(checkpoint), 'repository_commit':commit, 'split_sha256':split_hash,
         'train_samples':len(tr), 'validation_samples':len(va), 'torch':torch.__version__,
         'cuda':torch.version.cuda, 'trainable_parameters':sum(p.numel() for p in trainable),
         'precision':'fp32 with TF32 enabled', 'loss':'sample MSE', 'alpha':.5})
    if args.smoke:
        # Exercise a single and a dual product together and verify backbone updates.
        one = next(s for s in tr if len(data[s][1]) == 1)
        two = next(s for s in tr if len(data[s][1]) == 2)
        model.train(); optimizer.zero_grad(set_to_none=True)
        before = model.backbone.embed_tokens.weight.detach().clone()
        # Include largest inputs to test approximately the configured training memory load.
        worst = sorted((s for s in tr if s not in {one,two}),
                       key=lambda s: sum(len(p[1])**2 for p in data[s][1]), reverse=True)
        smoke_ids = ([one,two] + worst)[:max(2,args.batch_size)]
        p,y = predict_batch(model,smoke_ids,data,dictionary,device,rng,True,args.view_batch)
        loss = (p-y).square().mean(); loss.backward()
        grad = model.backbone.embed_tokens.weight.grad
        require(grad is not None and torch.isfinite(grad).all().item() and grad.abs().sum().item()>0,'No finite backbone gradient')
        torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
        optimizer.step()
        require(not torch.equal(before,model.backbone.embed_tokens.weight.detach()), 'Backbone did not update')
        score, actual, pred = validate(model, va[:2], data, dictionary, device, args, rng)
        save_best(out,model,1,args,signature,native_args,score,split_hash,va[:2],actual,pred)
        dump(out/'smoke_pass.json', {'loss':float(loss.item()),'validation':score,'peak_gib':torch.cuda.max_memory_allocated()/2**30})
        print('SMOKE PASSED', args.arm, flush=True)
        return
    loader = DataLoader(tr, batch_size=args.batch_size, shuffle=True, collate_fn=identity,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    total_steps = args.epochs * math.ceil(len(loader)/args.accumulation)
    warm = max(1, round(.06 * total_steps))
    def lr_factor(step):
        if step < warm: return (step+1)/warm
        return max(0., (total_steps-step)/max(1,total_steps-warm))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    best = float('inf')
    for epoch in range(1,args.epochs+1):
        model.train(); optimizer.zero_grad(set_to_none=True)
        epoch_sse = 0.; seen = 0; window_n = 0
        for j,batch in enumerate(loader,1):
            p,y = predict_batch(model,batch,data,dictionary,device,rng,True,args.view_batch)
            sse = (p-y).square().sum(); sse.backward()
            epoch_sse += sse.item(); seen += len(batch); window_n += len(batch)
            if j % args.accumulation == 0 or j == len(loader):
                # Divide by actual number of samples, including short final window.
                for param in trainable:
                    if param.grad is not None: param.grad.div_(window_n)
                torch.nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True)
                optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True); window_n=0
        require(seen == len(tr),'Incomplete epoch')
        score, actual, pred = validate(model,va,data,dictionary,device,args,rng)
        history = {'epoch':epoch,'train_mse':epoch_sse/seen,**score,'lr':optimizer.param_groups[0]['lr']}
        with (out/'history.jsonl').open('a') as f: f.write(json.dumps(history,allow_nan=False)+'\n')
        print(json.dumps(history,allow_nan=False),flush=True)
        if score['rmse'] < best:
            best = score['rmse']
            save_best(out,model,epoch,args,signature,native_args,score,split_hash,va,actual,pred)
    dump(out/'complete.json', {'best_validation_rmse':best, 'epochs':args.epochs})


if __name__ == '__main__':
    main()
