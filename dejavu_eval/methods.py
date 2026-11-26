"""Base methods = feature providers. A provider maps an image path to l2-normalised patch features [L, d] on the
60x60 grid of an 840x840 padded image, plus the object mask that the base pipeline uses (or None).

TLR, CleanDIFT and DIY-SC all follow the GeoAware-SC layout: features are extracted once per image (and its
horizontal flip) next to the dataset, replacing `JPEGImages` with a feature folder:

    <dataset>/<feature_dir>/<...>/<image>_sd.pt         dict of SD feature maps s3 [1,640,60,60], s4, s5 (lower res)
    <dataset>/<feature_dir>/<...>/<image>_dino.pt       DINOv2 map [1,768,60,60]
    <dataset>/<feature_dir>/<...>/<image>_mask.png      object mask (TLR's mask pipeline)
    <dataset>/<feature_dir>/<...>/<image>_{sd,dino,mask}_flip.*   the same for the flipped image

To add a base method, subclass FeatureProvider (or register a GeoAwareFeatures configuration) and add a config.
"""
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .third_party.diysc.projection_network import AggregationNetwork

NUM_PATCHES = 60
SD_DIMS = 640 + 1280 + 1280


class FeatureProvider:
    num_patches = NUM_PATCHES

    def __call__(self, image_path, flip=False):
        """-> (features [L, d] l2-normalised, pixel mask [H, W] float or None)"""
        raise NotImplementedError


def _normalise(feats, per_block=False, eps=1e-10):
    if per_block:                                    # SD and DINO blocks are normalised separately first
        sd, dino = feats[..., :SD_DIMS], feats[..., SD_DIMS:]
        feats = torch.cat([sd / (torch.linalg.norm(sd, dim=-1, keepdim=True) + eps),
                           dino / (torch.linalg.norm(dino, dim=-1, keepdim=True) + eps)], dim=-1)
    return feats / (torch.linalg.norm(feats, dim=-1, keepdim=True) + eps)


def load_mask(path, threshold=127):
    return (torch.from_numpy(np.array(Image.open(path).convert('L'))) > threshold).float()


class GeoAwareFeatures(FeatureProvider):
    """Precomputed SD+DINOv2 (or DINOv2-only) features, optionally passed through a trained aggregation network.

    feature_dir : folder that replaces `JPEGImages` in the image path (e.g. 'features', 'features_cleandift').
    only_dino   : use the DINOv2 map only (DIY-SC dagger).
    aggregator  : path to an AggregationNetwork checkpoint (DIY-SC); None concatenates the raw features (TLR,
                  CleanDIFT zero-shot), in which case SD and DINO are normalised separately before concatenation.
    """

    def __init__(self, feature_dir='features', only_dino=False, aggregator=None, projection_dim=768,
                 mask_dir=None, device='cuda'):
        self.feature_dir, self.only_dino, self.device = feature_dir, only_dino, device
        self.mask_dir = mask_dir or feature_dir
        self.net = None
        if aggregator:
            dims = [768] if only_dino else [640, 1280, 1280, 768]
            self.net = AggregationNetwork(feature_dims=dims, projection_dim=projection_dim, device=device)
            self.net.load_pretrained_weights(torch.load(aggregator, map_location=device))
            self.net.to(device).eval()

    def _paths(self, image_path, flip, folder):
        base = os.path.splitext(image_path.replace('JPEGImages', folder))[0]
        return base, '_flip' if flip else ''

    @torch.no_grad()
    def __call__(self, image_path, flip=False):
        n, dev = self.num_patches, self.device
        base, sfx = self._paths(image_path, flip, self.feature_dir)
        dino = torch.load(f'{base}_dino{sfx}.pt', map_location=dev).to(dev)
        if self.only_dino:
            if dino.shape[-2:] != (n, n):
                dino = F.interpolate(dino, size=(n, n), mode='bilinear', align_corners=False)
            x = dino
        else:
            sd = {k: v.to(dev) for k, v in torch.load(f'{base}_sd{sfx}.pt', map_location=dev).items()}
            x = torch.cat([sd['s3'],
                           F.interpolate(sd['s4'], size=(n, n), mode='bilinear', align_corners=False),
                           F.interpolate(sd['s5'], size=(n, n), mode='bilinear', align_corners=False),
                           dino], dim=1)
        if self.net is not None:
            x = self.net(x)
        feats = x.reshape(1, -1, n * n).permute(0, 2, 1)[0]                     # [L, d]
        feats = _normalise(feats, per_block=self.net is None and not self.only_dino)
        mbase, msfx = self._paths(image_path, flip, self.mask_dir)
        mask_path = f'{mbase}_mask{msfx}.png'
        return feats, (load_mask(mask_path) if os.path.exists(mask_path) else None)


def build_method(cfg, device='cuda'):
    """cfg: the `features` block of a method config."""
    kind = cfg.get('type', 'geoaware')
    if kind == 'geoaware':
        return GeoAwareFeatures(feature_dir=cfg.get('dir', 'features'), only_dino=cfg.get('only_dino', False),
                                aggregator=cfg.get('aggregator'), projection_dim=cfg.get('projection_dim', 768),
                                mask_dir=cfg.get('mask_dir'), device=device)
    raise ValueError(f'unknown feature provider {kind!r}')
