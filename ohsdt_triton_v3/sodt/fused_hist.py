"""General-K prototype that accumulates reachability directly into a score histogram."""
import torch
import triton
import triton.language as tl
from .direct import _subtree_masks
from .hist import _best_group, _multiclass_rows, _zeta_step, supports


@triton.jit
def _route_hist(Meta, Pos, Neg, Y, Zeta, Costs, Rows,
                N: tl.constexpr, H: tl.constexpr, M: tl.constexpr, BINS: tl.constexpr,
                PR: tl.constexpr, PS: tl.constexpr, NR: tl.constexpr, NS: tl.constexpr,
                B: tl.constexpr):
    tree = tl.program_id(0)
    sample = tl.arange(0, B)
    hist = tl.full((BINS,), 0, tl.int32)
    for chunk in range(tl.cdiv(N, B)):
        ix = chunk * B + sample
        options = tl.full((B,), (1 << H) - 1, tl.int32)
        for split in tl.static_range(H - 1):
            off = (tree.to(tl.int64) * (H - 1) + split) * 3
            rule = tl.load(Meta + off).to(tl.int64)
            left = tl.load(Meta + off + 1)
            right = tl.load(Meta + off + 2)
            negative = tl.load(Neg + rule * NR + ix * NS, ix < N, other=0)
            positive = tl.load(Pos + rule * PR + ix * PS, ix < N, other=0)
            options &= ~(tl.where(negative != 0, left, 0) | tl.where(positive != 0, right, 0))
        cls = tl.load(Y + ix, ix < N, other=0).to(tl.int32)
        if M == 2:
            rev = tl.inline_asm_elementwise("brev.b32 $0, $1;", constraints="=r,r", args=[options],
                                            dtype=tl.uint32, is_pure=True, pack=1) >> (32 - H)
            key = (rev.to(tl.int32) ^ tl.where(cls == 1, (1 << H) - 1, 0)) * 2 + cls
        else:
            key = (cls << H) + options
        hist += tl.histogram(tl.where(ix < N, key, 0), BINS)
    bins = tl.arange(0, BINS)
    hist -= tl.where(bins == 0, tl.cdiv(N, B) * B - N, 0)
    if M == 2:
        for b in tl.static_range(H):
            hist = _zeta_step(hist, ((bins >> (b + 1)) & 1) != (bins & 1),
                              BINS >> (b + 2), 1 << (b + 1))
        errors = tl.sum(tl.reshape(hist, (1 << H, 2)), axis=1)
        cost, row = tl.min(errors, axis=0, return_indices=True)
        tl.store(Costs + tree, cost)
        tl.store(Rows + tree, row)
    else:
        for b in tl.static_range(H):
            hist = _zeta_step(hist, (bins & (1 << b)) != 0,
                              BINS >> (b + 1), 1 << b)
        tl.store(Zeta + tree.to(tl.int64) * BINS + bins, hist)


def scorer(trees, p, n, y, M, H):
    """Return per-tree (costs, label indices) for the exact unconstrained objective."""
    if (not supports(M, H) or trees.ndim != 2 or p.ndim != 2 or p.shape != n.shape
            or trees.dtype not in (torch.int32, torch.int64) or not trees.is_cuda
            or not (trees.device == p.device == n.device == y.device) or y.ndim != 1
            or p.shape[1] != y.numel() or y.dtype != torch.int64 or not y.is_contiguous()
            or not 1 <= trees.shape[1] <= 8191 or y.numel() >= 2**31-1):
        raise ValueError("unsupported heap, masks, labels, or Cartesian row count")
    T, W = trees.shape
    N = y.numel()
    result = torch.empty((2, T), device=y.device, dtype=torch.int64)
    costs, rows = result.unbind()
    if not T or not N:
        result.zero_()
        return costs, rows
    meta = trees
    if H > 1:
        meta = torch.empty((T, H - 1, 3), device=y.device, dtype=torch.int32)
        _subtree_masks[(T, H - 1)](trees, meta, W, H, *trees.stride(), triton.next_power_of_2(W),
                                   W.bit_length() - 1)
    bins = triton.next_power_of_2(M << H)
    zeta = torch.empty((T, bins), device=y.device, dtype=torch.int32) if M != 2 else trees
    tile = min(1024, triton.next_power_of_2(N))
    _route_hist[(T,)](meta, p, n, y, zeta, costs, rows, N, H, M, bins, *p.stride(), *n.stride(), tile)
    if M != 2:
        total = M ** H
        tile = min(256, triton.next_power_of_2(total))
        groups = triton.cdiv(total, tile)
        keys = torch.empty((T, groups), dtype=torch.int64, device=y.device) if groups > 1 else rows
        _multiclass_rows[(T, groups)](zeta, costs, rows, keys, M, H, bins, total, groups, tile)
        if groups > 1:
            _best_group[(T,)](keys, costs, rows, groups, total, triton.next_power_of_2(groups))
    return costs, rows
