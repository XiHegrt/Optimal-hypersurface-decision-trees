"""Exact unconstrained scores from packed reachable leaves, in heap order."""

import torch
import triton
import triton.language as tl


def supports(M, H):
    """Limits bound the per-tree histogram and Cartesian product workspace."""
    return 1 <= H <= 10 and 1 <= M <= 10 and M ** H <= 1 << 20


@triton.jit
def _zeta_step(values, replace, GROUPS: tl.constexpr, STRIDE: tl.constexpr):
    pairs = tl.reshape(values, (GROUPS, 2, STRIDE))
    pair_sums = tl.broadcast_to(tl.sum(pairs, axis=1)[:, None, :],
                                (GROUPS, 2, STRIDE))
    return tl.where(replace, tl.reshape(pair_sums, values.shape), values)


@triton.jit
def _count_masks(Masks, Labels, Zeta, Costs, Rows,
                 N: tl.constexpr, H: tl.constexpr, M: tl.constexpr,
                 BINS: tl.constexpr, BLOCK: tl.constexpr):
    tree = tl.program_id(0)
    positions = tl.arange(0, BLOCK)
    histogram = tl.full((BINS,), 0, tl.int32)
    for chunk in range(tl.cdiv(N, BLOCK)):
        sample = chunk * BLOCK + positions
        mask = tl.load(Masks + tree.to(tl.int64) * N + sample, sample < N, other=0)
        category = tl.load(Labels + sample, sample < N, other=0).to(tl.int32)
        if M == 2:
            # Cartesian binary row indices put the first leaf in the most significant bit.
            rev = tl.inline_asm_elementwise("brev.b32 $0, $1;", constraints="=r,r",
                                            args=[mask], dtype=tl.uint32,
                                            is_pure=True, pack=1) >> (32 - H)
            key = (rev.to(tl.int32) ^ tl.where(category == 1, (1 << H) - 1, 0)) * 2 + category
        else:
            key = (category << H) + mask
        histogram += tl.histogram(tl.where(sample < N, key, 0), BINS)
    bins = tl.arange(0, BINS)
    # Triton 3.2 may alias out-of-range keys. Charge padding to bin 0 and remove it.
    histogram -= tl.where(bins == 0, tl.cdiv(N, BLOCK) * BLOCK - N, 0)
    if M == 2:
        # At row r, count class-0 masks contained in r and class-1 masks disjoint from r.
        # Complementing class-1 mask keys turns the second sum into an upper-subset sum.
        for b in tl.static_range(H):
            histogram = _zeta_step(histogram, ((bins >> (b + 1)) & 1) != (bins & 1),
                                   BINS >> (b + 2), 1 << (b + 1))
        costs = tl.sum(tl.reshape(histogram, (1 << H, 2)), axis=1)
        cost, row = tl.min(costs, axis=0, return_indices=True)
        tl.store(Costs + tree, cost)
        tl.store(Rows + tree, row)
    else:
        for b in tl.static_range(H):
            histogram = _zeta_step(histogram, (bins & (1 << b)) != 0,
                                   BINS >> (b + 1), 1 << b)
        tl.store(Zeta + tree.to(tl.int64) * BINS + bins, histogram)


@triton.jit
def _multiclass_rows(Zeta, Costs, Rows, Keys,
                     M: tl.constexpr, H: tl.constexpr, BINS: tl.constexpr,
                     TOTAL: tl.constexpr, GROUPS: tl.constexpr, BLOCK: tl.constexpr):
    tree, group = tl.program_id(0), tl.program_id(1)
    rows = group * BLOCK + tl.arange(0, BLOCK)
    errors = tl.full((BLOCK,), 0, tl.int32)
    for category in tl.static_range(M):
        wrong = tl.full((BLOCK,), 0, tl.int32)
        for leaf in tl.static_range(H):
            digit = (rows // (M ** (H - 1 - leaf))) % M
            wrong |= (digit != category).to(tl.int32) << leaf
        errors += tl.load(Zeta + tree.to(tl.int64) * BINS + (category << H) + wrong)
    cost, local = tl.min(tl.where(rows < TOTAL, errors, 2147483647),
                         axis=0, return_indices=True)
    row = group * BLOCK + local
    if GROUPS == 1:
        tl.store(Costs + tree, cost)
        tl.store(Rows + tree, row)
    else:
        tl.store(Keys + tree.to(tl.int64) * GROUPS + group, cost.to(tl.int64) * TOTAL + row)


@triton.jit
def _best_group(Keys, Costs, Rows, GROUPS: tl.constexpr, TOTAL: tl.constexpr,
                BLOCK: tl.constexpr):
    tree = tl.program_id(0)
    group = tl.arange(0, BLOCK)
    key = tl.min(tl.load(Keys + tree.to(tl.int64) * GROUPS + group, group < GROUPS,
                         other=9223372036854775807), axis=0)
    tl.store(Costs + tree, key // TOTAL)
    tl.store(Rows + tree, key % TOTAL)


def score_masks(masks, y, M, H):
    """Return (cost, first Cartesian label row) per tree for the packed [T,N] masks."""
    if not supports(M, H):
        raise ValueError("requires 1 <= H <= 10, 1 <= M <= 10, M ** H <= 2 ** 20")
    if (masks.ndim != 2 or masks.dtype != torch.int32 or not masks.is_contiguous()
            or not masks.is_cuda or y.device != masks.device or y.dtype != torch.int64
            or y.ndim != 1 or not y.is_contiguous() or y.numel() != masks.shape[1]):
        raise ValueError("expected contiguous CUDA int32[T,N] masks and int64[N] labels")
    trees, samples = masks.shape
    if samples >= 2 ** 31 - 1:
        raise ValueError("histogram counts require fewer than 2 ** 31 - 1 samples")
    result = torch.empty((2, trees), dtype=torch.int64, device=y.device)
    costs, rows = result.unbind()
    if not trees or not samples:
        result.zero_()
        return costs, rows
    bins = triton.next_power_of_2(M << H)
    zeta = (torch.empty((trees, bins), dtype=torch.int32, device=y.device)
            if M != 2 else masks)
    sample_tile = min(2048, triton.next_power_of_2(samples))
    _count_masks[(trees,)](masks, y, zeta, costs, rows, samples, H, M, bins, sample_tile)
    if M != 2:
        total = M ** H
        row_tile = min(256, triton.next_power_of_2(total))
        groups = triton.cdiv(total, row_tile)
        keys = torch.empty((trees, groups), dtype=torch.int64, device=y.device) if groups > 1 else rows
        _multiclass_rows[(trees, groups)](zeta, costs, rows, keys, M, H, bins, total, groups, row_tile)
        if groups > 1:
            _best_group[(trees,)](keys, costs, rows, groups, total, triton.next_power_of_2(groups))
    return costs, rows
