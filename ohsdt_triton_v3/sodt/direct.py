"""CUDA prototype for the unconstrained exact reachable-leaf objective.

The input trees are full binary trees in heap order; -2 denotes a leaf,
-1 an unused slot. The class vector contains integer labels in [0, M).
"""
import torch
import triton
import triton.language as tl


def supports(M, H):
    return 1 <= H <= 30 and M >= 1 and M ** H <= 65536


@triton.jit
def _subtree_masks(Trees, Meta, W: tl.constexpr, H: tl.constexpr,
                   ST: tl.constexpr, SW: tl.constexpr,
                   BW: tl.constexpr, DEPTH: tl.constexpr):
    tree = tl.program_id(0).to(tl.int64)
    slots = tl.arange(0, BW)
    nodes = tl.load(Trees + tree * ST + slots * SW, slots < W, other=-1)
    leaf = nodes == -2
    bits = tl.where(leaf, 1 << tl.maximum(tl.cumsum(leaf.to(tl.int32)) - 1, 0), 0)
    internal = nodes >= 0
    rank = tl.program_id(1)
    this_node = internal & (tl.cumsum(internal.to(tl.int32)) == rank + 1)
    split_slot = tl.sum(tl.where(this_node, slots + 1, 0), 0)
    rule = tl.sum(tl.where(this_node, nodes, 0), 0)
    ancestors = slots + 1
    left = tl.full((BW,), 0, tl.int32)
    right = tl.full((BW,), 0, tl.int32)
    for _ in tl.static_range(DEPTH):
        left |= tl.where(ancestors == 2 * split_slot, bits, 0)
        right |= tl.where(ancestors == 2 * split_slot + 1, bits, 0)
        ancestors = ancestors >> 1
    # Fields per split: rule id, bits lost on strict negative, bits lost on strict positive.
    off = (tree * (H - 1) + rank) * 3
    tl.store(Meta + off, rule)
    tl.store(Meta + off + 1, tl.sum(left, 0))
    tl.store(Meta + off + 2, tl.sum(right, 0))


@triton.jit
def _pack(Meta, Pos, Neg, Out, N: tl.constexpr, H: tl.constexpr,
          PR: tl.constexpr, PN: tl.constexpr, NR: tl.constexpr, NN: tl.constexpr,
          B: tl.constexpr):
    tree = tl.program_id(0).to(tl.int64)
    sample = tl.program_id(1) * B + tl.arange(0, B)
    keep = tl.full((B,), (1 << H) - 1, tl.int32)
    for i in tl.static_range(H - 1):
        off = (tree * (H - 1) + i) * 3
        rule = tl.load(Meta + off).to(tl.int64)
        left = tl.load(Meta + off + 1)
        right = tl.load(Meta + off + 2)
        negative = tl.load(Neg + rule * NR + sample * NN, sample < N, other=0) != 0
        positive = tl.load(Pos + rule * PR + sample * PN, sample < N, other=0) != 0
        keep &= ~(tl.where(negative, left, 0) | tl.where(positive, right, 0))
    tl.store(Out + tree * N + sample, keep, sample < N)


def pack(trees, pos, neg, H):
    """Pack each tree/sample's reachable leaves into an int32, low bit first."""
    if (trees.ndim != 2 or pos.ndim != 2 or pos.shape != neg.shape
            or not trees.is_cuda or not (trees.device == pos.device == neg.device)
            or not 1 <= H <= 30 or not 1 <= trees.size(1) <= 8191
            or trees.dtype not in (torch.int32, torch.int64)):
        raise ValueError("unsupported heap shape, leaf count or device")
    T, W = trees.shape
    N = pos.size(1)
    masks = torch.empty((T, N), device=trees.device, dtype=torch.int32)
    if not T or not N:
        return masks
    if H == 1:
        return masks.fill_(1)
    meta = torch.empty((T, H - 1, 3), device=trees.device, dtype=torch.int32)
    _subtree_masks[(T, H - 1)](trees, meta, W, H, *trees.stride(), triton.next_power_of_2(W),
                               W.bit_length() - 1, num_warps=4)
    B = 128
    _pack[(T, triton.cdiv(N, B))](meta, pos, neg, masks, N, H, *pos.stride(), *neg.stride(), B)
    return masks


@triton.jit
def _scores(Masks, Y, Best, Costs, Labels, N: tl.constexpr, H: tl.constexpr,
            M: tl.constexpr, L: tl.constexpr, G: tl.constexpr,
            A: tl.constexpr, B: tl.constexpr):
    tree = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1)
    rows = group * A + tl.arange(0, A)
    sample = tl.arange(0, B)
    errors = tl.full((A,), 0, tl.int32)
    if M == 2:
        ones = tl.full((A,), 0, tl.int32)
        for j in tl.static_range(H):
            ones |= ((rows >> (H - 1 - j)) & 1) << j
    for block in range(tl.cdiv(N, B)):
        ix = block * B + sample
        mask = tl.load(Masks + tree * N + ix, ix < N, other=0)
        y = tl.load(Y + ix, ix < N, other=0).to(tl.int32)
        if M == 2:
            matches = tl.where(y[None, :] == 1, ones[:, None], ~ones[:, None])
            hit = (mask[None, :] & matches) != 0
        else:
            hit = tl.full((A, B), False, tl.int1)
            for j in tl.static_range(H):
                cls = (rows // (M ** (H - 1 - j))) % M
                hit |= ((mask & (1 << j)) != 0)[None, :] & (cls[:, None] == y[None, :])
        errors += tl.sum(((~hit) & (ix < N)[None, :]).to(tl.int32), 1)
    # Encode a (cost, canonical label row) pair as an order-preserving integer.
    key = tl.min(tl.where(rows < L, errors.to(tl.int64) * L + rows, 0x7fffffffffffffff), 0)
    if G == 1:
        tl.store(Costs + tree, key // L)
        tl.store(Labels + tree, key % L)
    else:
        tl.store(Best + tree * G + group, key)


@triton.jit
def _winner(Best, Costs, Labels, G: tl.constexpr, B: tl.constexpr, L: tl.constexpr):
    tree = tl.program_id(0).to(tl.int64)
    groups = tl.arange(0, B)
    key = tl.min(tl.load(Best + tree * G + groups, groups < G, other=0x7fffffffffffffff), 0)
    tl.store(Costs + tree, key // L)
    tl.store(Labels + tree, key % L)


def score_masks(masks, y, M, H):
    """Minimize the exact error over canonical labelings, tie-breaking by row."""
    if (not supports(M, H) or masks.ndim != 2 or y.ndim != 1 or y.size(0) != masks.size(1)
            or not masks.is_cuda or y.device != masks.device or not masks.is_contiguous()
            or not y.is_contiguous() or masks.dtype != torch.int32 or y.dtype != torch.int64
            or masks.size(1) >= 2 ** 31):
        raise ValueError("unsupported packed score input")
    T, N = masks.shape
    L = M ** H
    A = min(triton.next_power_of_2(L), 16)
    B = min(triton.next_power_of_2(max(1, N)), 256)
    groups = triton.cdiv(L, A)
    costs = y.new_empty(T)
    labels = y.new_empty(T)
    # Limit partial winners to 32 MiB; no T x L x N allocation.
    chunk = max(1, (32 << 20) // (groups * 8))
    for start in range(0, T, chunk):
        batch = masks[start:start + chunk]
        count = len(batch)
        best = y.new_empty((count, groups)) if groups > 1 else costs
        _scores[(count, groups)](batch, y, best, costs[start:], labels[start:], N, H, M, L,
                                 groups, A, B, num_warps=4)
        if groups > 1:
            _winner[(count,)](best, costs[start:], labels[start:], groups,
                              triton.next_power_of_2(groups), L)
    return costs, labels
