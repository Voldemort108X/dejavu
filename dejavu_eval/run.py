"""Evaluate a base method with and without Déjà Vu on a benchmark.

    python -m dejavu_eval.run --method configs/methods/tlr.yaml --benchmark spair71k --paths configs/paths.yaml \
        --out results/tlr_spair71k [--subsample 10] [--categories cat,dog] [--legacy]

Writes <out>/errors.npz (per-keypoint error / reference size for every decoder) and <out>/summary.json (PCK).
"""
import argparse
import copy
import fnmatch
import json
import os
import sys

import numpy as np
import torch
import yaml

from .benchmarks import get_benchmark
from .methods import build_method
from .pipeline import evaluate, pck


def resolve(cfg, benchmark):
    """Apply the config's per-benchmark overrides (keys may be glob patterns; decoders are matched by name)."""
    cfg = copy.deepcopy(cfg)
    for pattern, over in (cfg.pop('benchmarks', None) or {}).items():
        if not fnmatch.fnmatch(benchmark, pattern):
            continue
        for key, val in over.items():
            if key == 'decoders':
                for d in cfg['decoders']:
                    d.update(val.get(d['name'], {}))
            elif isinstance(val, dict) and isinstance(cfg.get(key), dict):
                cfg[key].update(val)
            else:
                cfg[key] = val
    return cfg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--method', required=True, help='method config (configs/methods/*.yaml)')
    ap.add_argument('--benchmark', required=True,
                    help='spair71k | spair-u | pfpascal | ap10k-intra | ap10k-cross-species | ap10k-cross-family')
    ap.add_argument('--paths', default='configs/paths.yaml')
    ap.add_argument('--split', default='test')
    ap.add_argument('--subsample', type=int, default=0, help='pairs per category (seed 42); 0 = all')
    ap.add_argument('--categories', default='', help='comma-separated subset of categories')
    ap.add_argument('--shard', default='', help="'i/n': pairs i, i+n, ... of every category")
    ap.add_argument('--legacy', action='store_true',
                    help="decode keypoints with the paper code's patch-0 rule (see pipeline._queries)")
    ap.add_argument('--set', nargs='*', default=[], metavar='DECODER.KEY=VALUE',
                    help='override a decoder setting, e.g. dejavu.lam=1.0')
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args(argv)

    cfg = resolve(yaml.safe_load(open(a.method)), a.benchmark)
    for s in a.set:
        key, val = s.split('=', 1)
        dec, field = key.split('.', 1)
        next(d for d in cfg['decoders'] if d['name'] == dec)[field] = yaml.safe_load(val)
    roots = yaml.safe_load(open(a.paths))
    roots['split'] = a.split
    bench, alphas = get_benchmark(a.benchmark, roots)
    agg = cfg['features'].get('aggregator')
    if agg and not os.path.isabs(agg):
        cfg['features']['aggregator'] = os.path.join(roots.get('ckpt_root', '.'), agg)
    provider = build_method(cfg['features'], device=a.device)

    os.makedirs(a.out, exist_ok=True)
    print(json.dumps(dict(config=cfg, benchmark=a.benchmark, split=a.split, subsample=a.subsample,
                          legacy=a.legacy), indent=1), flush=True)
    res = evaluate(bench, provider, cfg['decoders'], adapt_flip=cfg.get('adapt_flip', False),
                   subsample=a.subsample, legacy=a.legacy, mask_dilation=cfg.get('mask_dilation', 3),
                   categories=[c for c in a.categories.split(',') if c] or None,
                   shard=tuple(int(x) for x in a.shard.split('/')) if a.shard else None)
    np.savez_compressed(os.path.join(a.out, 'errors.npz'), **res)
    scores = pck(res, alphas)
    summary = dict(method=cfg['name'], benchmark=a.benchmark, split=a.split, subsample=a.subsample, shard=a.shard, categories=a.categories,
                   legacy=a.legacy, alphas=list(alphas), n_keypoints=int(res['err'].shape[1]),
                   n_pairs=int(len(np.unique(res['pair']))), pck=scores, config=cfg, argv=sys.argv)
    json.dump(summary, open(os.path.join(a.out, 'summary.json'), 'w'), indent=1)
    head = '  '.join(f'@{x:.2f}' for x in alphas)
    print(f'\n{cfg["name"]} on {a.benchmark} ({summary["n_pairs"]} pairs, {summary["n_keypoints"]} keypoints)')
    print(f'{"":10s} per keypoint {head}    | per image {head}')
    for name, s in scores.items():
        print(f'{name:10s} ' + '  '.join(f'{x:6.2f}' for x in s['per_kpt']) + '   | '
              + '  '.join(f'{x:6.2f}' for x in s['per_img']))


if __name__ == '__main__':
    torch.set_grad_enabled(False)
    main()
