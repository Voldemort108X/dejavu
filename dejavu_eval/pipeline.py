"""One evaluation loop for every (base method, benchmark): features are loaded once per pair and every decoder in
the config is scored on the same features, with the same masks, pose alignment and refinement.

Per pair:
  1. source / target features and object masks from the base method;
  2. each decoder maps every visible source keypoint to a target patch (`dejavu.nn_decode` or `dejavu.dejavu_decode`);
  3. window soft-argmax refines the selected patch to pixels;
  4. with adaptive pose alignment, steps 1-3 are repeated on the flipped source, and the flipped predictions replace
     the original ones when the flipped source is closer to the target (pose.pose_distance);
  5. the error of every mutually visible keypoint is divided by the pair's PCK reference size and stored.
"""
import time

import numpy as np
import torch
from tqdm import tqdm

from dejavu import dejavu_decode, kpts_to_patch_idx, nn_decode, patch_mask, window_soft_argmax
from .benchmarks import IMAGE_SIZE
from .pose import flip_replaceable, flipped_source_keypoints, pose_distance


def _queries(kps, num_patches, legacy):
    """Indices of the keypoints to decode and their source patches.

    clean (default): every visible source keypoint.
    legacy: the paper code's rule, which treats patch 0 as "no keypoint" instead of reading the visibility flag;
            it differs only when a visible keypoint lies in patch 0, or, in the flipped source, where invisible
            keypoints (stored at x = 0) map to patch `num_patches` and are decoded (and added to the source mask).
    """
    idx = kpts_to_patch_idx(kps, IMAGE_SIZE, num_patches)
    keep = (idx != 0) if legacy else (kps[:, 2] > 0)
    q = torch.nonzero(keep, as_tuple=True)[0]
    return q, idx[q]


def decode_pair(decoders, f1, f2, kps1, m1, m2, num_patches, legacy, dilation):
    """-> {decoder name: [K, 2] predicted pixels (zeros for keypoints not decoded)}"""
    K, dev = kps1.shape[0], f1.device
    sm = patch_mask(m1.to(dev), num_patches, dilation) if m1 is not None else None
    tm = patch_mask(m2.to(dev), num_patches, dilation) if m2 is not None else None
    out = {}
    for d in decoders:
        pred = torch.zeros(K, 2, device=dev)
        q, qidx = _queries(kps1, num_patches, d.get('legacy', legacy))
        if q.numel():
            qidx_d = qidx.to(dev)
            if d['rule'] == 'nn':                    # greedy top-1 over all target patches (no mask)
                m = nn_decode(f1, f2, qidx_d)
                refine_mask = None
            elif d['rule'] == 'dejavu':
                use_mask = d.get('use_mask', True)
                m = dejavu_decode(f1, f2, qidx_d, (num_patches, num_patches),
                                  src_mask=sm if use_mask else None, tgt_mask=tm if use_mask else None,
                                  lam=d['lam'], top_p=d.get('top_p', 0.9), tau=d.get('tau', 0.1),
                                  k_min=d.get('k_min', 1), k_max=d.get('k_max', 30))
                refine_mask = tm if use_mask else None
            else:
                raise ValueError(d['rule'])
            pred[q] = window_soft_argmax(f1[qidx_d], f2, m, num_patches, IMAGE_SIZE,
                                         window=d.get('window', 5), beta=d.get('beta', 0.01), tgt_mask=refine_mask)
        out[d['name']] = pred
    return out


@torch.no_grad()
def evaluate(benchmark, provider, decoders, adapt_flip=False, subsample=0, categories=None, legacy=False,
             mask_dilation=3, shard=None, log=print):
    """Returns a dict of numpy arrays: err [n_decoders, n_kpts] (error / reference size), cat, pair, kpt, flip.

    shard=(i, n) evaluates pairs i, i+n, i+2n, ... of every category. A decoder may set `legacy` itself.
    """
    n = provider.num_patches
    names = [d['name'] for d in decoders]
    store = dict(err=[], cat=[], pair=[], kpt=[], flip=[])
    t0 = time.time()
    for cat in categories or benchmark.categories():
        data = benchmark.load(cat, subsample=subsample)
        flip_ok = adapt_flip and data.permute_list is not None
        pairs = range(len(data)) if shard is None else range(shard[0], len(data), shard[1])
        for i in tqdm(pairs, desc=cat, leave=False):
            k1, k2 = data.kps[2 * i], data.kps[2 * i + 1]
            vis = (k1[:, 2] * k2[:, 2]) > 0
            if not vis.any():
                continue
            f1, m1 = provider(data.files[2 * i])
            f2, m2 = provider(data.files[2 * i + 1])
            preds = decode_pair(decoders, f1, f2, k1, m1, m2, n, legacy, mask_dilation)
            used_flip = False
            if flip_ok and m1 is not None and m2 is not None:
                f1f, m1f = provider(data.files[2 * i], flip=True)
                if m1f is not None:
                    k1f = flipped_source_keypoints(k1, vis, data.permute_list, IMAGE_SIZE)
                    preds_f = decode_pair(decoders, f1f, f2, k1f, m1f, m2, n, legacy, mask_dilation)
                    used_flip = pose_distance(f1f, f2, m1f, m2, n) < pose_distance(f1, f2, m1, m2, n)
                    if used_flip:
                        rep = flip_replaceable(k1, k2, vis, data.permute_list, IMAGE_SIZE).to(f1.device)
                        for name in names:
                            preds[name][rep] = preds_f[name][rep]
            gt = k2[vis][:, :2].to(f1.device)
            ref = float(data.ref_size[i])
            err = torch.stack([(preds[name][vis] - gt).norm(dim=-1) for name in names]) / ref
            store['err'].append(err.cpu().numpy().astype(np.float32))
            nv = int(vis.sum())
            store['cat'] += [cat] * nv
            store['pair'] += [f'{cat}/{i}'] * nv
            store['kpt'].append(data.used_kps[vis].numpy())
            store['flip'] += [used_flip] * nv
        log(f'{cat}: {len(data)} pairs ({time.time() - t0:.0f}s)')
    return dict(err=np.concatenate(store['err'], 1), decoders=np.array(names), cat=np.array(store['cat']),
                pair=np.array(store['pair']), kpt=np.concatenate(store['kpt']), flip=np.array(store['flip']))


def pck(result, alphas):
    """-> {decoder: {'per_kpt': [..], 'per_img': [..]}} in percent, pooled over all keypoints / all pairs."""
    _, pair_id = np.unique(result['pair'], return_inverse=True)
    counts = np.bincount(pair_id)
    out = {}
    for j, name in enumerate(result['decoders']):
        e = result['err'][j]
        out[str(name)] = dict(
            per_kpt=[float(100 * (e < a).mean()) for a in alphas],
            per_img=[float(100 * (np.bincount(pair_id, weights=(e < a).astype(float)) / counts).mean())
                     for a in alphas])
    return out
