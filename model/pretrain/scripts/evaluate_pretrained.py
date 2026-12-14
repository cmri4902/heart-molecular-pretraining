#!/usr/bin/env python3
"""HEART frozen-checkpoint benchmark; run from the HEART repository.

Reuses the production Model B checkpoint's preprocessing args, HEART task/criterion and
General checkpoint scoring weights by default (or continual weights on request).
Uni-Core Trainer validation iterator/metric reducer. Never loads an optimizer,
training dataset, training iterator, or calls a training/save-checkpoint step.
Only run with trusted local checkpoints (torch.load uses pickle).
"""
import argparse
import copy
import csv
import gc
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT = Path('/project/yli4/ypan')
ARMS = ROOT / 'runs/h200/CMRI_model/arms'
CHECKPOINTS = {
    'general': ROOT / 'runs/h200/full/heart-h200-b448-v1/checkpoint_best.pt',
    'model_a': ARMS / 'CMRI_model-continual-ugi-v2/checkpoint_best.pt',
    'model_b': ARMS / 'CMRI_model-continual-ugi-lnpdb-v2-ckpt-gbf-v2/checkpoint_best.pt',
}
LIPID = ROOT / 'lipid_library'
U_SHA = 'd844e3e6f154bf0b3f39bede8495af25797c02286fa3bed7dc79d4e707b591da'
DATASETS = {'lnpdb': ('valid_lnpdb', 498), 'ugi': ('valid', 30365),
            'general': ('valid_general', 98844)}
OBJECTIVES = ('loss', 'masked_acc', 'masked_token_loss', 'masked_coord_loss',
              'masked_dist_loss', 'contrastive_loss', 'x_norm_loss',
              'delta_pair_repr_norm_loss')
ARCH_KEYS = ('arch', 'encoder_layers', 'encoder_embed_dim', 'encoder_ffn_embed_dim',
             'encoder_attention_heads', 'activation_fn', 'pooler_activation_fn',
             'post_ln', 'dict_name', 'only_polar', 'max_atoms', 'max_seq_len')
CONTINUAL_WEIGHTS = {'masked_token_loss': .5, 'masked_coord_loss': 1.,
           'masked_dist_loss': 5., 'contrastive_loss': 10.,
           'x_norm_loss': .01, 'delta_pair_repr_norm_loss': .01}
ORIGINAL_WEIGHTS = {**CONTINUAL_WEIGHTS, 'masked_token_loss': 1.,
                    'masked_coord_loss': 5., 'masked_dist_loss': 10.}


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def jsonable(x):
    if hasattr(x, 'item'):
        return jsonable(x.item())
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        raise ValueError('Non-finite metric/config value: ' + repr(x))
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return str(x)


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.partial')
    tmp.write_text(json.dumps(jsonable(obj), indent=2, sort_keys=True) + '\n')
    tmp.replace(path)


def read_checkpoint(path, torch):
    # Trusted institutional checkpoints only. No checkpoint contents are changed.
    try:
        state = torch.load(str(path), map_location='cpu', weights_only=False)
    except TypeError:
        state = torch.load(str(path), map_location='cpu')
    if not isinstance(state, dict) or 'model' not in state or 'args' not in state:
        raise ValueError(f'Expected a full Uni-Core checkpoint with args/model: {path}')
    return state


def namespace(raw):
    return SimpleNamespace(**copy.deepcopy(raw if isinstance(raw, dict) else vars(raw)))


def check_equal(args, key, wanted):
    got = getattr(args, key, None)
    if got != wanted:
        raise ValueError(f'Reference checkpoint {key}={got!r}, expected {wanted!r}')


def prepare_args(raw, cli, out, subset):
    args = namespace(raw)
    for k, v in {'batch_size': 448, 'batch_size_valid': 448, 'seed': 1,
                 'mode': 'train', 'contrastive_view_mode': 'independent',
                 'fp16': True, **CONTINUAL_WEIGHTS}.items():
        check_equal(args, k, v)
    # Preserve the actual production preprocessing and task (including a local
    # GBF fix if it is implemented in the registered Model B task).
    if not str(args.task).startswith('unimol_contrastive_lipid_sources'):
        raise ValueError(f'Unexpected Model B task: {args.task}')
    args.data = str(Path(cli.data or args.data).resolve(strict=True))
    args.user_dir = str(cli.repo / 'model/unimol')
    args.valid_subset = subset
    args.source_mixture_report = str(out / 'source_manifest.json')
    # Defaults below are operational only; they do not change chemistry or losses.
    args.distributed_world_size = 1
    args.distributed_rank = 0
    args.device_id = 0
    args.distributed_init_method = None
    args.cpu = False
    args.no_save = True
    args.save_dir = str(out)
    args.tmp_save_dir = str(out)
    args.tensorboard_logdir = None
    args.max_valid_steps = None  # evaluate the entire fixed held-out set
    args.ema_decay = 0.0       # explicitly evaluate saved model, not EMA
    args.validate_with_ema = False
    # Keep production fixed-validation seed if specified; otherwise use seed 1
    # for a reproducible common benchmark. Record it in evaluation_config.json.
    if getattr(args, 'fixed_validation_seed', None) is None:
        args.fixed_validation_seed = args.seed
    expected = {
        'lnpdb_splits': LIPID / 'lnpdb_heart/lmdb_qc_min6/splits.json',
        'lnpdb_3d_view': LIPID / 'lnpdb_heart/lmdb_qc_min6/final_dataset_view.json',
        'lipid_splits': LIPID / 'lmdb/splits.json',
        'ugi_molecular_split': LIPID / 'ugi_molecular_split_v2/molecular_split.json',
        'lipid_3d_view': ROOT / 'audits/ugi_3d_final_view/final_dataset_view.json',
    }
    required = {'lnpdb': ('lnpdb_splits', 'lnpdb_3d_view'),
                'ugi': ('lipid_splits', 'ugi_molecular_split', 'lipid_3d_view'),
                'general': ()}[cli.dataset]
    for k in required:
        actual = Path(getattr(args, k, None) or expected[k]).resolve(strict=True)
        if actual != expected[k].resolve(strict=True):
            raise ValueError(f'Reference {k} differs from expected dataset: {actual}')
        setattr(args, k, str(actual))
    if cli.dataset == 'ugi':
        if sha(args.ugi_molecular_split) != U_SHA:
            raise ValueError('Unexpected Ugi v2 split checksum')
        check_equal(args, 'ugi_molecular_split_sha256', U_SHA)
    return args, {k: {'path': getattr(args, k), 'sha256': sha(getattr(args, k))}
                  for k in required}


def fingerprint(sample, torch):
    """Hash complete collated CPU inputs/targets to compare actual batches."""
    h = hashlib.sha256()
    def visit(x):
        if torch.is_tensor(x):
            t = x.detach().cpu().contiguous()
            h.update(str(t.dtype).encode())
            h.update(repr(tuple(t.shape)).encode())
            h.update(memoryview(t.numpy()).cast('B'))
        elif isinstance(x, dict):
            for k in sorted(x):
                h.update(str(k).encode() + b'\0')
                visit(x[k])
        elif isinstance(x, (list, tuple)):
            h.update(str(len(x)).encode() + b'\0')
            for v in x:
                visit(v)
        else:
            h.update(repr(x).encode() + b'\0')
    visit(sample)
    return h.hexdigest()


def check_architecture(stored, reference, models):
    a, b = namespace(stored), namespace(reference)
    for n in (a, b):
        fn = models.ARCH_CONFIG_REGISTRY.get(n.arch)
        if fn is not None:
            fn(n)
    differences = {k: [getattr(a, k, None), getattr(b, k, None)] for k in ARCH_KEYS
                   if getattr(a, k, None) != getattr(b, k, None)}
    if differences:
        raise ValueError(f'Architecture/representation mismatch: {differences}')


def evaluate(label, path, common, subset, expected_n, out, torch, utils,
             tasks, models, metrics, Trainer, previous):
    print(f'\n===== {label}: {path} =====', flush=True)
    args = namespace(common)
    args.source_mixture_report = str(out / f'{label}_source_manifest.json')
    state = read_checkpoint(path, torch)
    original_args = namespace(state['args'])
    check_architecture(original_args, args, models)
    # Verify dictionary bytes when the original checkpoint's dictionary is still available.
    reference_dict = Path(args.data) / args.dict_name
    source_dict = Path(original_args.data) / original_args.dict_name
    dict_verified = source_dict.is_file() and sha(source_dict) == sha(reference_dict)
    if source_dict.is_file() and not dict_verified:
        raise ValueError(f'Dictionary mismatch: {source_dict}')
    history = state.get('optimizer_history') or []
    ck_updates = history[-1].get('num_updates') if history else None
    task = tasks.setup_task(args)
    model = task.build_model(args)
    model.load_state_dict(state['model'], strict=True)
    del state
    gc.collect()
    model.requires_grad_(False)
    criterion = task.build_loss(args)
    task.load_dataset(subset, combine=False, epoch=1)
    if len(task.dataset(subset)) != expected_n:
        raise ValueError(f'{subset} size {len(task.dataset(subset))} != {expected_n}')
    trainer = Trainer(args, task, model, criterion)
    trainer.model.eval()
    trainer.loss.eval()
    batches, logs, total = [], [], 0
    with torch.no_grad(), utils.torch_seed(args.fixed_validation_seed):
        trainer.begin_valid_epoch(1)
        iterator = trainer.get_valid_iterator(subset).next_epoch_itr(
            shuffle=False, set_dataset_epoch=False)
        with metrics.aggregate(new_root=True) as agg:
            for i, sample in enumerate(iterator):
                if not isinstance(sample, dict) or not sample:
                    raise ValueError(f'Unexpected empty/dummy batch {i}')
                nviews = int(sample['net_input']['src_tokens'].shape[0])
                if nviews % 2 or not 2 <= nviews // 2 <= 448:
                    raise ValueError(f'Invalid contrastive batch size {nviews}')
                n = nviews // 2
                identity = {'batch': i + 1, 'molecules': n, 'views': nviews,
                            'input_sha256': fingerprint(sample, torch)}
                if previous is not None and (i >= len(previous) or identity != previous[i]):
                    raise ValueError(f'Model inputs differ at {label} batch {i+1}')
                result = trainer.valid_step(sample, raise_oom=True)
                # Preserve native logging values for official batch-mean reducer.
                logs.extend(result)
                row = dict(identity, raw_logging_outputs=jsonable(result))
                batches.append(row)
                total += n
                print(json.dumps(row), flush=True)
            if total != expected_n or (previous is not None and len(batches) != len(previous)):
                raise ValueError(f'Incomplete/mismatched evaluation: {total}/{expected_n}')
            task.reduce_metrics(logs, trainer.get_loss(), subset)
        stats = jsonable(agg.get_smoothed_values())
    for k in OBJECTIVES:
        if k not in stats and k not in ('x_norm_loss', 'delta_pair_repr_norm_loss'):
            raise ValueError(f'Missing official metric: {k}')
    if getattr(trainer, '_optimizer', None) is not None:
        raise RuntimeError('Unexpected optimizer initialization')
    result = {'model': label, 'checkpoint': str(path), 'checkpoint_updates': ck_updates,
              'original_loss_weights': {k: getattr(original_args, k, None) for k in CONTINUAL_WEIGHTS},
              'evaluation_loss_weights': {k: getattr(args, k) for k in CONTINUAL_WEIGHTS},
              'dictionary_verified_against_original_path': dict_verified,
              'molecules': total, 'batches': len(batches), **stats}
    write_json(out / f'{label}_batches.json', batches)
    write_json(out / f'{label}_metrics.json', result)
    print('RESULT ' + json.dumps(jsonable(result)), flush=True)
    identity = [{k: row[k] for k in ('batch', 'molecules', 'views', 'input_sha256')}
                for row in batches]
    del trainer, criterion, model, task, iterator, logs, batches, sample
    gc.collect()
    torch.cuda.empty_cache()
    return result, identity


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', choices=DATASETS, default='lnpdb')
    ap.add_argument('--repo', type=Path, default=Path.cwd())
    ap.add_argument('--output', type=Path, default=ROOT / 'evaluation/pretrained')
    ap.add_argument('--loss-protocol', choices=('original', 'continual'),
                    default='original', help='Common scoring weights (default: General original)')
    ap.add_argument('--data', help='Override General data directory containing dict.txt')
    for label, default in CHECKPOINTS.items():
        ap.add_argument('--' + label.replace('_', '-'), type=Path, default=default)
    cli = ap.parse_args()
    cli.repo = cli.repo.resolve(strict=True)
    output = cli.output.resolve()
    paths = {k: getattr(cli, k).resolve(strict=True) for k in CHECKPOINTS}
    if not (cli.repo / 'model/unimol').is_dir():
        ap.error('--repo must point to the HEART repository root')
    os.chdir(cli.repo / 'model')
    sys.path.insert(0, str(cli.repo / 'model'))
    import torch
    from unicore import utils, tasks, models, metrics
    from unicore.trainer import Trainer
    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA GPU is required; submit to the HPC GPU partition')
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    utils.set_jit_fusion_options()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s %(message)s')
    subset, expected_n = DATASETS[cli.dataset]
    run = os.environ.get('SLURM_JOB_ID') or time.strftime('%Y%m%d-%H%M%S')
    out = output / cli.dataset / run
    out.mkdir(parents=True, exist_ok=False)
    ref = read_checkpoint(paths['model_b'], torch)
    args, manifest = prepare_args(ref['args'], cli, out, subset)
    del ref
    gc.collect()
    # Verify the historical General objective against the actual checkpoint.
    general_ref = read_checkpoint(paths['general'], torch)
    general_args = namespace(general_ref['args'])
    for k, v in ORIGINAL_WEIGHTS.items():
        check_equal(general_args, k, v)
    del general_ref, general_args
    gc.collect()
    scoring = ORIGINAL_WEIGHTS if cli.loss_protocol == 'original' else CONTINUAL_WEIGHTS
    for k, v in scoring.items():
        setattr(args, k, v)
    print('Evaluation loss protocol: ' + cli.loss_protocol + ' ' + json.dumps(scoring), flush=True)
    utils.import_user_module(args)
    write_json(out / 'evaluation_config.json', vars(args))
    write_json(out / 'evaluation_manifest.json', {
        'dataset': cli.dataset, 'subset': subset, 'expected_molecules': expected_n,
        'source_metadata': manifest, 'checkpoints': {k: str(v) for k,v in paths.items()},
        'dictionary_sha256': sha(Path(args.data) / args.dict_name),
        'torch_version': torch.__version__, 'gpu': torch.cuda.get_device_name(0),
        'reference': 'Model B production preprocessing args; common scoring weights',
        'loss_protocol': cli.loss_protocol, 'evaluation_loss_weights': scoring,
        'aggregation': 'native Uni-Core task.reduce_metrics; sample_size=1 per batch',
        'weights_updated': False, 'status': 'RUNNING'})
    rows, previous = [], None
    for label, path in paths.items():
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        result, identity = evaluate(label, path, args, subset, expected_n, out,
                                     torch, utils, tasks, models, metrics, Trainer, previous)
        previous = identity
        rows.append(result)
        fields = ['model', 'checkpoint_updates', 'molecules', 'batches', *OBJECTIVES]
        with (out / 'comparison.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)
    meta = json.loads((out / 'evaluation_manifest.json').read_text())
    meta['status'] = 'COMPLETE'
    meta['identical_collated_inputs'] = True
    meta['batch_sizes'] = [x['molecules'] for x in previous]
    write_json(out / 'evaluation_manifest.json', meta)
    print(f'\nCOMPLETE: {out / "comparison.csv"}', flush=True)
    print((out / 'comparison.csv').read_text(), flush=True)


if __name__ == '__main__':
    main()
