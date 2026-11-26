"""Keypoint-transfer benchmarks: SPair-71k, SPair-U, PF-Pascal and the three AP-10K splits.

Every image is resized with its aspect ratio kept and zero-padded to a square of IMAGE_SIZE pixels (840, as in
GeoAware-SC / TLR, CleanDIFT and DIY-SC); keypoints are mapped onto that canvas. Invisible keypoints are (0, 0, 0).
A category yields 2N image paths (source, target, source, target, ...), keypoints [2N, K, 3] (x, y, visibility),
the PCK reference size of each pair in pixels, and the left/right keypoint permutation used by adaptive pose alignment.
"""
import csv
import json
import os
from dataclasses import dataclass
from glob import glob
from typing import List, Optional

import numpy as np
import torch
from PIL import Image

from .third_party.diysc.geoware import AP10K_FLIP, SPAIR_FLIP, renumber_indices

IMAGE_SIZE = 840
PASCAL_CLASSES = ['aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat', 'chair', 'cow',
                  'diningtable', 'dog', 'horse', 'motorbike', 'person', 'pottedplant', 'sheep', 'sofa', 'train',
                  'tvmonitor']


@dataclass
class Category:
    name: str
    files: List[str]                 # 2N image paths
    kps: torch.Tensor                # [2N, K, 3] on the padded IMAGE_SIZE canvas
    ref_size: torch.Tensor           # [N] PCK reference size in pixels (bbox max side; image size for PF-Pascal)
    used_kps: torch.Tensor           # [K] original keypoint ids kept (those visible in at least one image)
    permute_list: Optional[list]     # left/right permutation over the kept keypoints, None if undefined

    def __len__(self):
        return len(self.files) // 2


def pad_keypoints(kps, width, height, size=IMAGE_SIZE):
    """Map keypoints [K, 3] of a (width x height) image onto the zero-padded size x size canvas."""
    kps = kps.clone()
    scale = size / max(width, height)
    kps[:, [0, 1]] *= scale
    if height < width:
        kps[:, 1] += int((size - int(np.around(size * height / width))) / 2)
    elif width < height:
        kps[:, 0] += int((size - int(np.around(size * width / height))) / 2)
    kps *= kps[:, 2:3].clone()                       # invisible keypoints -> (0, 0, 0)
    return kps, scale


def _subsample(items, n):
    if n:
        np.random.seed(42)                           # same subset as the paper's --TEST_SAMPLE runs
        items = [items[i] for i in np.random.choice(len(items), n)]
    return items


def _keep_used(kps):
    used, = torch.where(kps[:, :, 2].any(dim=0))
    return kps[:, used, :], used


def _permute_list(flip_anno, used):
    """Restrict a left/right table to the kept keypoints and renumber it (as GeoAware-SC does)."""
    if flip_anno is None:
        return None
    if sum(len(i) if isinstance(i, list) else 1 for i in flip_anno) == len(used):
        return flip_anno
    used = set(used.tolist())
    kept = []
    for item in flip_anno:
        item = [item] if isinstance(item, int) else item
        t = [i for i in item if i in used]
        if t:
            kept.append(t)
    return renumber_indices(kept, counter=[0])


class SPair:
    """SPair-71k; with `annotation_root` set, SPair-U (new keypoints on the same test pairs, images from SPair-71k)."""

    def __init__(self, root, split='test', annotation_root=None):
        self.root, self.split = root, split
        self.ann = annotation_root or root
        self.unseen = annotation_root is not None
        self.pair_dir = 'PairAnnotation'
        self.image_dir = 'ImageAnnotation'

    def categories(self):
        return sorted(os.listdir(os.path.join(self.ann, self.image_dir)))

    def load(self, category, subsample=0):
        pairs = _subsample(sorted(glob(f'{self.ann}/{self.pair_dir}/{self.split}/*:{category}.json')), subsample)
        files, kps, ref = [], [], []
        for pair in pairs:
            with open(pair) as f:
                data = json.load(f)
            pair_kps = []
            for side, size_key in (('src', 'src_imsize'), ('trg', 'trg_imsize')):
                name = data[f'{side}_imname']
                with open(f'{self.ann}/{self.image_dir}/{category}/{name.replace(".jpg", ".json")}') as f:
                    points = json.load(f)['kps']
                k = torch.zeros(30, 3)                # SPair keypoint ids are 0..29 (one SPair-U file has a stray extra key)
                for i in range(30):
                    if points.get(str(i)) is not None:
                        k[i, :2] = torch.tensor(points[str(i)]).float()
                        k[i, 2] = 1
                w, h = data[size_key][:2]
                k, scale = pad_keypoints(k, w, h)
                pair_kps.append(k)
                files.append(f'{self.root}/JPEGImages/{category}/{name}')
            x1, y1, x2, y2 = data['trg_bndbox']
            ref.append(max(y2 - y1, x2 - x1) * scale)
            kps += pair_kps
        kps, used = _keep_used(torch.stack(kps))
        perm = None if self.unseen else _permute_list(SPAIR_FLIP[category], used)
        return Category(category, files, kps, torch.tensor(ref, dtype=torch.float64), used, perm)


class PFPascal:
    """PF-Pascal; PCK is normalised by the (padded) image size."""

    def __init__(self, root, split='test'):
        self.root, self.split = root, split

    def categories(self):
        return sorted(os.listdir(os.path.join(self.root, 'Annotations')))

    @staticmethod
    def _points(xs, ys):
        x = np.array([float(v) for v in xs.split(';')])
        y = np.array([float(v) for v in ys.split(';')])
        k = torch.zeros(20, 3)
        k[:, :2] = -1
        k[:len(x), 0] = torch.from_numpy(x.astype(np.float32))
        k[:len(x), 1] = torch.from_numpy(y.astype(np.float32))
        k[:len(x), 2] = 1
        return k

    def load(self, category, subsample=0):
        with open(f'{self.root}/{self.split}_pairs_pf_pascal.csv') as f:
            rows = [r for r in csv.reader(f)][1:]
        cid = PASCAL_CLASSES.index(category) + 1
        rows = _subsample([r for r in rows if int(r[2]) == cid], subsample)
        parent = os.path.dirname(os.path.abspath(self.root))
        files, kps = [], []
        for r in rows:
            for img, xs, ys in ((r[0], r[3], r[4]), (r[1], r[5], r[6])):
                path = os.path.join(parent, img)
                w, h = Image.open(path).size
                kps.append(pad_keypoints(self._points(xs, ys), w, h)[0])
                files.append(path)
        kps, used = _keep_used(torch.stack(kps))
        ref = torch.full((len(rows),), float(IMAGE_SIZE), dtype=torch.float64)
        return Category(category, files, kps, ref, used, None)


class AP10K:
    """AP-10K correspondence benchmark of TLR (GeoAware-SC): intra-species, cross-species or cross-family."""

    def __init__(self, root, subset='intra-species', split='test'):
        assert subset in ('intra-species', 'cross-species', 'cross-family'), subset
        self.root, self.subset = root, subset
        self.split = split + {'intra-species': '', 'cross-species': '_cross_species',
                              'cross-family': '_cross_family'}[subset]

    def categories(self):
        ann = os.path.join(self.root, 'ImageAnnotation')
        families = os.listdir(ann)
        if self.subset == 'intra-species':
            cats = [s for fam in families for s in os.listdir(os.path.join(ann, fam))]
        elif self.subset == 'cross-species':
            cats = [fam for fam in families if len(os.listdir(os.path.join(ann, fam))) > 1]
        else:
            cats = ['all']
        cats = sorted(cats)
        if self.split.startswith('val') and 'king cheetah' in cats:
            cats.remove('king cheetah')              # absent from the validation split
        return cats

    def _local(self, path, kind):
        """Pair files store paths of the machine that built them; keep the part below ImageAnnotation/."""
        rel = path.split('ImageAnnotation/')[-1]
        if kind == 'image':
            rel = rel.replace('json', 'jpg')
        return os.path.join(self.root, 'ImageAnnotation' if kind == 'ann' else 'JPEGImages', rel)

    def load(self, category, subsample=0):
        pairs = _subsample(sorted(glob(f'{self.root}/PairAnnotation/{self.split}/*:{category}.json')), subsample)
        files, kps, ref = [], [], []
        for pair in pairs:
            with open(pair) as f:
                data = json.load(f)
            for side in ('src', 'trg'):
                with open(self._local(data[f'{side}_json_path'], 'ann')) as f:
                    ann = json.load(f)
                k = torch.tensor(ann['keypoints']).view(-1, 3).float()
                k[:, -1] /= 2
                k, scale = pad_keypoints(k, ann['width'], ann['height'])
                kps.append(k)
                files.append(self._local(data[f'{side}_json_path'], 'image'))
            ref.append(max(ann['bbox'][3], ann['bbox'][2]) * scale)   # target bbox (l, t, w, h)
        kps, used = _keep_used(torch.stack(kps))
        return Category(category, files, kps, torch.tensor(ref, dtype=torch.float64), used,
                        _permute_list(AP10K_FLIP, used))


# name -> (constructor, PCK thresholds reported in the paper)
BENCHMARKS = {
    'spair71k': (lambda c: SPair(c['spair_root'], c.get('split', 'test')), (0.10, 0.05, 0.01)),
    'spair-u': (lambda c: SPair(c['spair_root'], c.get('split', 'test'), annotation_root=c['spairu_root']),
                (0.10, 0.05, 0.01)),
    'pfpascal': (lambda c: PFPascal(c['pascal_root'], c.get('split', 'test')), (0.10, 0.05, 0.15)),
    'ap10k-intra': (lambda c: AP10K(c['ap10k_root'], 'intra-species', c.get('split', 'test')), (0.10, 0.05, 0.01)),
    'ap10k-cross-species': (lambda c: AP10K(c['ap10k_root'], 'cross-species', c.get('split', 'test')),
                            (0.10, 0.05, 0.01)),
    'ap10k-cross-family': (lambda c: AP10K(c['ap10k_root'], 'cross-family', c.get('split', 'test')),
                           (0.10, 0.05, 0.01)),
}


def get_benchmark(name, roots):
    """roots: dict with spair_root / spairu_root / pascal_root / ap10k_root (and optionally split)."""
    make, alphas = BENCHMARKS[name]
    return make(roots), alphas
