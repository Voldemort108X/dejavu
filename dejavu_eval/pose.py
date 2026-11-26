"""Adaptive pose alignment (TLR / GeoAware-SC): decode from the source image and from its horizontal flip, and keep
the flipped predictions when the flipped source is closer to the target in feature space.

`pose_distance` is a vectorised float64 version of GeoAware-SC's distance: features are upsampled to a 64x64 grid,
background is filled with -1e5, and the score is the mean over source foreground cells of the L2 distance to the
nearest target cell.
"""
import torch
import torch.nn.functional as F

from .third_party.diysc.geoware import flip_keypoints, permute_indices


@torch.no_grad()
def pose_distance(feat1, feat2, mask1, mask2, num_patches=60, resolution=64):
    dev = feat1.device
    up = lambda f: F.interpolate(f.t().reshape(1, -1, num_patches, num_patches), size=(resolution, resolution),
                                 mode='bilinear').squeeze()
    down = lambda m: F.interpolate(m.to(dev)[None, None], size=(resolution, resolution), mode='nearest').squeeze()
    sm, tm = down(mask1), down(mask2)
    su, tu = up(feat1) * sm, up(feat2) * tm
    su[su == 0] = -100000
    tu[tu == 0] = -100000
    s = su.reshape(su.shape[0], -1).t()[sm.reshape(-1) == 1].double()
    t = tu.reshape(tu.shape[0], -1).t().double()
    d2 = (s * s).sum(1, keepdim=True) + (t * t).sum(1)[None] - 2 * s @ t.t()
    return d2.clamp(min=0).min(dim=1)[0].sqrt().float().mean().item()


def flipped_source_keypoints(kps_src, vis, permute_list, image_size):
    """Source keypoints as seen in the flipped source image (left/right ids swapped where both are visible)."""
    return flip_keypoints(kps_src, image_size, permute_indices(permute_list, vis))


def flip_replaceable(kps_src, kps_tgt, vis, permute_list, image_size):
    """[K] bool: mutually visible keypoints whose flipped counterpart is visible too (GeoAware-SC's rule)."""
    kf = flip_keypoints(kps_src * vis[:, None].float(), image_size, permute_indices(permute_list, None))
    return kf[:, 2] * kps_tgt[:, 2] * kps_src[:, 2] > 0
