"""Decoders D: (S, l_i) -> m_i that map a query's source patch to one target patch.

`nn_decode` is the greedy nearest-neighbour decoder (paper Eq. 2).
`dejavu_decode` is Déjà Vu (paper Eqs. 3-10): top-p recall, then cycle-distance re-ranking.
Both leave the features and the similarity matrix unchanged; they only change which patch is selected.
"""
import torch
import torch.nn.functional as F


def _masks(L, device, src_mask, tgt_mask):
    src = torch.ones(L, dtype=torch.bool, device=device) if src_mask is None else src_mask.to(device).bool().clone()
    tgt = torch.ones(L, dtype=torch.bool, device=device) if tgt_mask is None else tgt_mask.to(device).bool()
    return src, tgt


@torch.no_grad()
def nn_decode(feat_src, feat_tgt, query_idx, tgt_mask=None, query_feat=None):
    """Greedy decoder: argmax_m S[l_i, m] over the (optionally masked) target patches.

    Arguments are as in `dejavu_decode`. Returns [M] long, flat target patch index of each query.
    """
    q = feat_src[query_idx.to(feat_src.device).long()] if query_feat is None else query_feat
    sim = q @ feat_tgt.t()
    if tgt_mask is not None:
        sim = sim.masked_fill(~tgt_mask.to(sim.device).bool()[None], -float('inf'))
    return sim.argmax(dim=1)


@torch.no_grad()
def dejavu_decode(feat_src, feat_tgt, query_idx, grid_hw,
                  src_mask=None, tgt_mask=None,
                  lam=0.5, top_p=0.9, tau=0.1, k_min=1, k_max=30,
                  query_feat=None, return_info=False):
    """Déjà Vu decoder.

    Args:
        feat_src, feat_tgt: [L, d] l2-normalised patch features, row-major on an h x w grid (L = h*w).
        query_idx:          [M] long, flat source patch index l_i of each query keypoint.
        grid_hw:            (h, w) of the patch grid.
        src_mask, tgt_mask: optional [L] bool foreground masks; None uses every patch.
                            Query patches are always added to the source mask.
        lam:                weight lambda of the cycle-distance penalty (lam = 0 gives the top-1 of the pool,
                            i.e. nearest neighbour inside the target mask).
        top_p, tau:         nucleus threshold p and softmax temperature tau of the candidate pool.
        k_min, k_max:       clamp of the pool size K_i.
        query_feat:         optional [M, d] query features (e.g. bilinearly sampled at the keypoint) used for the
                            forward similarity instead of feat_src[query_idx]; the cycle distance is still measured
                            from the query's patch query_idx.
        return_info:        also return a dict with the pool size, candidates, their reverse nearest neighbours,
                            scores and cycle distances.

    Returns:
        [M] long, flat target patch index m_i of each query (and the info dict if return_info).
    """
    h, w = grid_hw
    L, dev = feat_src.shape[0], feat_src.device
    assert L == h * w, f'expected {h}*{w} patches, got {L}'
    query_idx = query_idx.to(dev).long()
    src_mask, tgt_mask = _masks(L, dev, src_mask, tgt_mask)
    src_mask[query_idx] = True                        # a query on the mask border is never dropped

    src_ids = src_mask.nonzero(as_tuple=True)[0]      # valid source patches
    tgt_ids = tgt_mask.nonzero(as_tuple=True)[0]      # valid target patches
    S = feat_src[src_ids] @ feat_tgt[tgt_ids].t()     # Eq. 1: cosine similarity            [Ls, Lt]
    if query_feat is None:
        row_of = torch.full((L,), -1, dtype=torch.long, device=dev)
        row_of[src_ids] = torch.arange(src_ids.numel(), device=dev)
        S_q = S[row_of[query_idx]]                    # rows of the queries                 [M, Lt]
    else:
        S_q = query_feat.to(dev) @ feat_tgt[tgt_ids].t()

    # Recall: adaptive top-p nomination (Eqs. 3-6)
    probs = F.softmax(S_q / tau, dim=-1)
    p_sorted, order = probs.sort(dim=-1, descending=True)
    K = ((p_sorted.cumsum(-1) >= top_p).float().argmax(-1) + 1).clamp(k_min, k_max)   # pool size K_i
    cand = order[:, :int(K.max())]                    # candidates m_{i,k} (index into tgt_ids)
    cand_sim = S_q.gather(1, cand)

    # Rerank: reverse nearest neighbour and cycle distance (Eqs. 7-8)
    back = src_ids[S.argmax(dim=0)][cand]             # l<-_{i,k}, flat source patch index
    dy = (back // w - (query_idx // w)[:, None]).float()
    dx = (back % w - (query_idx % w)[:, None]).float()
    d_cyc = torch.sqrt(dy ** 2 + dx ** 2)             # in grid units

    # Combined score and selection (Eqs. 9-10)
    R = cand_sim - lam * d_cyc / w
    in_pool = torch.arange(cand.shape[1], device=dev)[None] < K[:, None]
    k_hat = R.masked_fill(~in_pool, -1e9).argmax(dim=1)
    m_hat = tgt_ids[cand.gather(1, k_hat[:, None])[:, 0]]
    if not return_info:
        return m_hat
    return m_hat, dict(pool_size=K, candidates=tgt_ids[cand], sim=cand_sim, reverse_nn=back, d_cyc=d_cyc, score=R,
                       in_pool=in_pool, k_hat=k_hat)
