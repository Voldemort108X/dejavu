"""Déjà Vu on any two images with DINOv2 features: nearest neighbour vs. Déjà Vu for a few query points.

    python examples/demo.py --src a.jpg --tgt b.jpg --points 120,200 300,180 [--lam 0.5] [--out demo.png]

Points are (x, y) pixels in the source image. Without masks the pool and the reverse nearest neighbour range over all
patches (as on SOCO). Any backbone works: produce l2-normalised [h*w, d] patch features and call dejavu_decode.
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from dejavu import dejavu_decode, nn_decode  # noqa: E402

MEAN, STD = torch.tensor([0.485, 0.456, 0.406]), torch.tensor([0.229, 0.224, 0.225])


def load(path, size):
    img = Image.open(path).convert('RGB')
    x = torch.from_numpy(np.array(img.resize((size, size), Image.BICUBIC))).float() / 255
    return img, ((x - MEAN) / STD).permute(2, 0, 1)


@torch.no_grad()
def dinov2_features(model, x):
    tokens = model.forward_features(x[None])['x_norm_patchtokens'][0]          # [h*w, d]
    return F.normalize(tokens, dim=-1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', required=True)
    ap.add_argument('--tgt', required=True)
    ap.add_argument('--points', nargs='+', required=True, help='source points x,y in pixels')
    ap.add_argument('--size', type=int, default=644, help='resize side (multiple of 14)')
    ap.add_argument('--lam', type=float, default=0.5)
    ap.add_argument('--out', default='')
    a = ap.parse_args()

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14').to(dev).eval()
    (src_img, xs), (tgt_img, xt) = load(a.src, a.size), load(a.tgt, a.size)
    fs, ft = dinov2_features(model, xs.to(dev)), dinov2_features(model, xt.to(dev))
    n = a.size // 14

    pts = torch.tensor([[float(v) for v in p.split(',')] for p in a.points])
    sx, sy = src_img.size[0] / a.size, src_img.size[1] / a.size                 # original -> resized
    col = (pts[:, 0] / sx / 14).long().clamp(0, n - 1)
    row = (pts[:, 1] / sy / 14).long().clamp(0, n - 1)
    q = (row * n + col).to(dev)

    m_nn = nn_decode(fs, ft, q)
    m_dv, info = dejavu_decode(fs, ft, q, (n, n), lam=a.lam, return_info=True)
    tx, ty = tgt_img.size[0] / a.size * 14, tgt_img.size[1] / a.size * 14
    to_px = lambda m: [((int(i) % n + 0.5) * tx, (int(i) // n + 0.5) * ty) for i in m]
    for p, a_, b_, k in zip(pts.tolist(), to_px(m_nn), to_px(m_dv), info['pool_size'].tolist()):
        print(f'source ({p[0]:.0f}, {p[1]:.0f}) -> NN ({a_[0]:.0f}, {a_[1]:.0f})   Déjà Vu ({b_[0]:.0f}, {b_[1]:.0f})'
              f'   [pool of {k}]')

    if a.out:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 5))
        ax[0].imshow(src_img); ax[1].imshow(tgt_img)
        ax[0].scatter(pts[:, 0], pts[:, 1], c='yellow', edgecolors='k', s=60)
        for (x1, y1), (x2, y2) in zip(to_px(m_nn), to_px(m_dv)):
            ax[1].scatter([x1], [y1], marker='x', c='red', s=60)
            ax[1].scatter([x2], [y2], c='lime', edgecolors='k', s=60)
        ax[0].set_title('source'); ax[1].set_title('target: x = NN, o = Déjà Vu')
        for x in ax:
            x.axis('off')
        fig.savefig(a.out, bbox_inches='tight', dpi=120)
        print('saved', a.out)


if __name__ == '__main__':
    main()
