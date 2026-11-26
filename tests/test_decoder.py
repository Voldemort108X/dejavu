"""Checks the vectorised decoder against a direct, per-query reading of the paper's equations."""
import math
import itertools

import torch
import torch.nn.functional as F

from dejavu import dejavu_decode, kpts_to_patch_idx, nn_decode, patch_mask, window_soft_argmax


def reference_decode(fs, ft, query_idx, h, w, src_mask, tgt_mask, lam, top_p, tau, k_min, k_max):
    """Eqs. 3-10, one query at a time, restricted to the masked patches."""
    src_mask = src_mask.clone()
    src_mask[query_idx] = True
    src_ids = [i for i in range(h * w) if src_mask[i]]
    tgt_ids = [j for j in range(h * w) if tgt_mask[j]]
    out = []
    for l in query_idx.tolist():
        sims = torch.stack([fs[l] @ ft[j] for j in tgt_ids])
        probs = F.softmax(sims / tau, dim=0)
        order = torch.argsort(probs, descending=True, stable=True)
        cum, K = 0.0, len(order)
        for k, o in enumerate(order.tolist()):
            cum += probs[o].item()
            if cum >= top_p:
                K = k + 1
                break
        K = min(max(K, k_min), k_max)
        best, best_score = None, -math.inf
        for o in order[:K].tolist():
            m = tgt_ids[o]
            back = max(src_ids, key=lambda s: (fs[s] @ ft[m]).item())          # reverse NN, Eq. 7
            d = math.hypot(back // w - l // w, back % w - l % w)                 # Eq. 8
            score = sims[o].item() - lam * d / w                                 # Eq. 9
            if score > best_score:
                best, best_score = m, score
        out.append(best)
    return torch.tensor(out)


def _features(h, w, d=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    fs = F.normalize(torch.randn(h * w, d, generator=g), dim=1)
    ft = F.normalize(fs[torch.randperm(h * w, generator=g)] + 0.8 * torch.randn(h * w, d, generator=g), dim=1)
    sm = torch.rand(h * w, generator=g) < 0.6
    tm = torch.rand(h * w, generator=g) < 0.6
    q = torch.randint(0, h * w, (6,), generator=g)
    return fs.double(), ft.double(), sm, tm, q


def test_matches_reference():
    for (h, w), lam, seed in itertools.product([(12, 12), (9, 14)], [0.0, 0.5, 2.0], [0, 1, 2]):
        fs, ft, sm, tm, q = _features(h, w, seed=seed)
        kw = dict(lam=lam, top_p=0.9, tau=0.1, k_min=1, k_max=10)
        got = dejavu_decode(fs, ft, q, (h, w), sm, tm, **kw)
        ref = reference_decode(fs, ft, q, h, w, sm, tm, **kw)
        assert torch.equal(got, ref), (h, w, lam, seed, got, ref)


def test_lambda_zero_is_masked_nearest_neighbour():
    fs, ft, sm, tm, q = _features(10, 10)
    assert torch.equal(dejavu_decode(fs, ft, q, (10, 10), sm, tm, lam=0.0), nn_decode(fs, ft, q, tgt_mask=tm))


def test_query_feat_defaults_to_patch_feature():
    fs, ft, sm, tm, q = _features(10, 10)
    a = dejavu_decode(fs, ft, q, (10, 10), sm, tm)
    b = dejavu_decode(fs, ft, q, (10, 10), sm, tm, query_feat=fs[q])
    assert torch.equal(a, b)


def test_info_and_pool_bounds():
    fs, ft, sm, tm, q = _features(10, 10)
    m, info = dejavu_decode(fs, ft, q, (10, 10), sm, tm, k_max=5, return_info=True)
    assert ((info['pool_size'] >= 1) & (info['pool_size'] <= 5)).all()
    assert tm[m].all()                                        # selection stays inside the target mask
    assert torch.equal(info['candidates'].gather(1, info['k_hat'][:, None])[:, 0], m)


def test_helpers():
    kps = torch.tensor([[0.0, 0.0, 1.0], [839.0, 839.0, 1.0], [420.0, 14.0, 1.0]])
    assert kpts_to_patch_idx(kps, 840, 60).tolist() == [0, 3599, 60 + 30]
    mask = torch.zeros(840, 840)
    mask[400:440, 400:440] = 1
    pm = patch_mask(mask, 60, dilation_radius=1)
    assert pm.view(60, 60)[27:33, 27:33].any() and not pm.view(60, 60)[0, 0]
    f = F.normalize(torch.randn(3600, 8), dim=1)
    xy = window_soft_argmax(f[:2], f, torch.tensor([0, 3599]), 60, 840, window=None)
    assert xy.tolist() == [[7.0, 7.0], [833.0, 833.0]]


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for t in tests:
        t()
        print('ok', t.__name__)
