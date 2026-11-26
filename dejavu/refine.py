"""Helpers around the decoder: pixel <-> patch conversion, patch masks and window soft-argmax refinement."""
import torch
import torch.nn.functional as F


def kpts_to_patch_idx(kps_xy, image_size, num_patches):
    """[N, >=2] pixel keypoints (x, y) on a square image_size canvas -> [N] flat patch index (row-major)."""
    x = (num_patches / image_size * kps_xy[:, 0]).to(torch.int32).long()
    y = (num_patches / image_size * kps_xy[:, 1]).to(torch.int32).long()
    return num_patches * y + x


def patch_mask(mask, num_patches, dilation_radius=3):
    """Pixel mask [H, W] -> [num_patches**2] bool patch mask: nearest downsampling, then dilation in patch units."""
    m = F.interpolate(mask.float()[None, None], size=(num_patches, num_patches), mode='nearest')
    if dilation_radius > 0:
        k = 2 * dilation_radius + 1
        m = (F.conv2d(m, torch.ones(1, 1, k, k, device=m.device), padding=dilation_radius) > 0).float()
    return (m[0, 0] > 0.5).view(-1)


@torch.no_grad()
def window_soft_argmax(query_feat, feat_tgt, patch_idx, num_patches, image_size,
                       window=5, beta=0.01, tgt_mask=None):
    """Sub-patch refinement around the selected patch (the base methods' window soft-argmax).

    query_feat: [M, d] query features; feat_tgt: [L, d]; patch_idx: [M] selected flat target patch.
    The similarity is restricted to target patches within `window` patches of the selection (and to tgt_mask),
    softmax-weighted with temperature `beta`, and its expectation is returned in pixels, [M, 2] as (x, y).
    window=None returns the patch centre.
    """
    M, n, dev = query_feat.shape[0], num_patches, query_feat.device
    stride = image_size / n
    by, bx = patch_idx // n, patch_idx % n
    if window is None:
        return torch.stack([bx.float() * stride + stride / 2.0, by.float() * stride + stride / 2.0], 1)
    sim = query_feat @ feat_tgt.t()
    if tgt_mask is not None:
        sim = sim.masked_fill(~tgt_mask.to(dev).bool()[None], -float('inf'))
    sim = sim.view(M, n, n)
    rng = torch.arange(n, device=dev)
    in_y = (rng[None] >= (by - window).clamp(min=0)[:, None]) & (rng[None] < (by + window + 1).clamp(max=n)[:, None])
    in_x = (rng[None] >= (bx - window).clamp(min=0)[:, None]) & (rng[None] < (bx + window + 1).clamp(max=n)[:, None])
    sim = sim.masked_fill(~(in_y[:, :, None] & in_x[:, None, :]), -float('inf')).reshape(M, -1)
    prob = torch.exp((sim - sim.max(dim=1, keepdim=True)[0]) / beta)
    prob = (prob / prob.sum(dim=1, keepdim=True)).view(M, n, n)
    coord = rng.float()
    x = (prob.sum(dim=1) * coord).sum(dim=1) * stride + stride / 2.0
    y = (prob.sum(dim=2) * coord).sum(dim=1) * stride + stride / 2.0
    return torch.stack([x, y], 1)
