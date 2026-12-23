"""SOCO (Duenkel et al., 2026) with OmniProbe's own protocol, replacing only its argmax matching by Déjà Vu.

Faithful to OmniProbe's `correspondence_soco` task: same backbone instantiation and image size, SOCODataset,
bilinear query-feature sampling, `evaluate_matches`, PCK@0.1 averaged per pair, then per class, then over classes.
Both the argmax baseline and Déjà Vu are scored in one pass on identical features. SOCO has no object masks, so the
candidate pool and the reverse nearest neighbour range over all patches.

Run inside OmniProbe's environment (https://github.com/GenIntel/OmniProbe), from its repository root:

    SOCO_ROOT=/path/to/SOCOv1 .venv/bin/python /path/to/dejavu/integrations/soco/soco_eval.py \
        --backbone dinov2_b14 --split intra --out results/soco

Settings per backbone come from configs/soco.yaml; command-line flags override them.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import yaml
import torch.nn.functional as nn_F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from dejavu import dejavu_decode, nn_decode  # noqa: E402

CONFIG = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'configs', 'soco.yaml'))


def settings(config, backbone, cli):
    """Déjà Vu settings and OmniProbe overrides for a backbone: config defaults < backbone entry < CLI flags."""
    cfg = yaml.safe_load(open(config))
    entry = dict((cfg.get('backbones') or {}).get(backbone) or {})
    out = dict(cfg['dejavu'])
    out['override'] = list(entry.pop('override', []))
    out.update(entry)
    for k in ('lam', 'top_p', 'tau', 'k_max'):
        if getattr(cli, k) is not None:
            out[k] = getattr(cli, k)
    out['override'] += list(cli.override)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--backbone', required=True, help='OmniProbe backbone config, e.g. dinov2_b14')
    ap.add_argument('--split', default='intra', choices=['intra', 'cross'])
    ap.add_argument('--config', default=CONFIG, help='per-backbone settings (default: configs/soco.yaml)')
    ap.add_argument('--lam', type=float, default=None, help='override the config')
    ap.add_argument('--top_p', type=float, default=None, help='override the config')
    ap.add_argument('--tau', type=float, default=None, help='override the config')
    ap.add_argument('--k_max', type=int, default=None, help='override the config')
    ap.add_argument('--max_pairs', type=int, default=None)
    ap.add_argument('--classes', nargs='*', default=None)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--override', nargs='*', default=[], help='extra hydra overrides, e.g. backbone.time_step=261')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    st = settings(a.config, a.backbone, a)
    a.lam, a.top_p, a.tau, a.k_max, a.override = st['lam'], st['top_p'], st['tau'], st['k_max'], st['override']

    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    import omniprobe.scripts.eval_correspondence_soco as soco
    from omniprobe.datasets.soco import SOCODataset
    from omniprobe.tasks import _runner_extra_overrides
    from omniprobe.tasks.script_task import build_script_cfg

    cfg_dir = os.path.abspath(os.path.join(os.path.dirname(soco.__file__), '..', '..', 'configs'))
    with initialize_config_dir(config_dir=cfg_dir, version_base=None):
        run_cfg = compose('run', overrides=['task=correspondence_soco', f'backbone={a.backbone}'] + list(a.override))
    tcfg = build_script_cfg(run_cfg, extra_overrides=_runner_extra_overrides(run_cfg))   # OmniProbe's own cfg
    soco.set_seed(tcfg.random_seed)
    dev = torch.device('cuda')
    model = instantiate(tcfg.backbone, output='dense', return_multilayer=tcfg.multilayer).to(dev).eval()
    img_size = int(soco.resolve_correspondence_image_size(tcfg, model)['effective_image_size'])

    data_root = os.environ.get('SOCO_ROOT', tcfg.data_root)
    pair_subdir = f'PairAnnotations/{a.split}'
    classes = a.classes or sorted(d for d in os.listdir(os.path.join(data_root, pair_subdir))
                                  if os.path.isdir(os.path.join(data_root, pair_subdir, d)))
    thresh = float(tcfg.thresh)
    arms = ('baseline', 'dejavu')
    per_class = {arm: {} for arm in arms}
    t0 = time.time()

    for ci, cls in enumerate(classes):
        ds = SOCODataset(root=data_root, image_size=img_size, image_mean=tcfg.image_mean, use_bbox=tcfg.use_bbox,
                         class_name=cls, max_pairs=a.max_pairs if a.max_pairs is not None else tcfg.max_pairs,
                         pair_subdir=pair_subdir)
        if len(ds) == 0:
            continue
        dl = torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=a.workers)
        acc = {arm: {'sem': [], 'con': []} for arm in arms}
        for img_i, mask_i, kps_i, img_j, mask_j, kps_j, thresh_scale, meta in dl:
            with torch.no_grad():
                feats = model(torch.stack((img_i, img_j)).to(dev))
                if isinstance(feats, list):
                    feats = torch.cat(feats, dim=1)
                feats = nn_F.normalize(feats.float(), p=2, dim=1)
                H, W = feats.shape[-2:]
                S = img_i.shape[-1]
                ki, kj = kps_i.float().clone(), kps_j.float().clone()
                ki[:, :2] /= S
                kj[:, :2] /= S
                grid = (ki[:, :2] * 2 - 1)[None, None].to(dev)
                q = nn_F.grid_sample(feats[0][None], grid, mode='bilinear', align_corners=True)[0, :, 0].t()
                f_src = feats[0].reshape(feats.shape[1], -1).t()               # [H*W, C]
                f_tgt = feats[1].reshape(feats.shape[1], -1).t()
                kx = (ki[:, 0] * W).floor().clamp(0, W - 1).long().to(dev)
                ky = (ki[:, 1] * H).floor().clamp(0, H - 1).long().to(dev)
                idx = {'baseline': nn_decode(f_src, f_tgt, ky * W + kx, query_feat=q),   # OmniProbe's argmax
                       'dejavu': dejavu_decode(f_src, f_tgt, ky * W + kx, (H, W), lam=a.lam, top_p=a.top_p,
                                               tau=a.tau, k_max=a.k_max, query_feat=q)}
                for arm in arms:
                    pred = torch.stack((idx[arm] % W, idx[arm] // W), dim=-1).float().cpu() / W
                    m = soco.evaluate_matches({'pred': pred, 'gt_src': ki, 'gt_trg': kj,
                                               'thresh_scale': thresh_scale, 'meta': meta}, thresh)
                    if m['semantic'].numel() > 0:
                        acc[arm]['sem'].append((m['semantic'] < thresh).float().mean().item())
                    if m['concept'].numel() > 0:
                        acc[arm]['con'].append((m['concept'] < thresh).float().mean().item())
        for arm in arms:
            per_class[arm][cls] = (100 * float(np.mean(acc[arm]['sem'])) if acc[arm]['sem'] else float('nan'),
                                   100 * float(np.mean(acc[arm]['con'])) if acc[arm]['con'] else float('nan'))
        print(f'[{ci + 1}/{len(classes)}] {cls:24s} ' + '  '.join(
            f'{arm}: SOC {per_class[arm][cls][0]:5.1f} CC {per_class[arm][cls][1]:5.1f}' for arm in arms)
            + f'  ({time.time() - t0:.0f}s)', flush=True)

    results = {}
    for arm in arms:
        sem = [v[0] for v in per_class[arm].values() if not np.isnan(v[0])]
        con = [v[1] for v in per_class[arm].values() if not np.isnan(v[1])]
        results[arm] = {'SOC': float(np.mean(sem)), 'CC': float(np.mean(con))}
        print(f'MEAN {arm}: SOC {results[arm]["SOC"]:.2f} | CC {results[arm]["CC"]:.2f}')
    os.makedirs(a.out, exist_ok=True)
    json.dump({'backbone': a.backbone, 'split': a.split, 'overrides': a.override, 'image_size': img_size,
               'lam': a.lam, 'top_p': a.top_p, 'tau': a.tau, 'k_max': a.k_max, 'results': results,
               'per_class': per_class},
              open(os.path.join(a.out, f'soco_{a.backbone}_{a.split}.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
