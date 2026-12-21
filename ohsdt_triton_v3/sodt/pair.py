"""Exact unconstrained K=2 search on canonical leaf label rows."""

import torch
import triton
import triton.language as tl


@triton.jit
def _hist_score(reach, y, real, M: tl.constexpr, BINS: tl.constexpr, ROWS: tl.constexpr):
    # Each bin contains a class and a three-bit reachable-leaf subset.
    bins = tl.arange(0, BINS)
    hist = tl.histogram(tl.where(real, 8 * y + reach, 0), BINS)
    hist -= tl.where(bins == 0, tl.sum((~real).to(tl.int32), 0), 0)
    rows = tl.arange(0, ROWS)
    a = rows // (M * M)
    b = rows // M % M
    c = rows % M
    cls = bins // 8
    allowed = bins % 8
    hit = (((a[:, None] == cls[None, :]) & ((allowed[None, :] & 1) != 0)) |
           ((b[:, None] == cls[None, :]) & ((allowed[None, :] & 2) != 0)) |
           ((c[:, None] == cls[None, :]) & ((allowed[None, :] & 4) != 0)))
    cost = tl.sum(tl.where(hit, 0, hist[None, :]), 1)
    packed = cost * (M * M * M) + rows
    return tl.min(tl.where(rows < M * M * M, packed, 2147483647), 0)


@triton.jit
def _direct_score(first, second, third, y, real, M: tl.constexpr):
    best = tl.full((), 2147483647, tl.int32)
    for row in tl.static_range(M * M * M):
        hit = ((first & (y == row // (M * M))) |
               (second & (y == row // M % M)) |
               (third & (y == row % M)))
        errors = tl.sum((real & ~hit).to(tl.int32), 0)
        best = tl.minimum(best, errors * (M * M * M) + row)
    return best


@triton.jit
def _score(Pairs, Pos, Neg, Labels, Keys, N: tl.constexpr, RULES: tl.constexpr,
           M: tl.constexpr, SAMPLES: tl.constexpr, BINS: tl.constexpr, ROWS: tl.constexpr,
           HIST: tl.constexpr):
    i = tl.program_id(0)
    orient = i % 2
    pair = Pairs + (i // 2) * 6
    root = tl.load(pair + orient).to(tl.int64)
    child = tl.load(pair + 1 - orient).to(tl.int64)
    side = tl.load(pair + 3 + orient)
    valid = ((side == 1) | (side == -1)) & (root >= 0) & (root < RULES) & (child >= 0) & (child < RULES)
    if valid:
        s = tl.arange(0, SAMPLES)
        real = s < N
        root_l = tl.load(Neg + root * N + s, real, 0) == 0
        root_r = tl.load(Pos + root * N + s, real, 0) == 0
        child_l = tl.load(Neg + child * N + s, real, 0) == 0
        child_r = tl.load(Pos + child * N + s, real, 0) == 0
        y = tl.load(Labels + s, real, 0).to(tl.int32)
        # The shallow leaf occurs first in heap order on either side.
        left = side == 1
        first = tl.where(left, root_r, root_l)
        branch = tl.where(left, root_l, root_r)
        second = branch & child_l
        third = branch & child_r
        if HIST:
            reach = first.to(tl.int32) + 2 * second.to(tl.int32) + 4 * third.to(tl.int32)
            score_row = _hist_score(reach, y, real, M, BINS, ROWS)
        else:
            score_row = _direct_score(first, second, third, y, real, M)
        nlabels: tl.constexpr = M * M * M
        cost = (score_row // nlabels).to(tl.int64)
        label = score_row % nlabels
        heap_key = (root * 2 + left.to(tl.int64)) * RULES + child
        key = (cost * (2 * RULES * RULES) + heap_key) * nlabels + label
    else:
        key = tl.full((), 9223372036854775807, tl.int64)
    tl.store(Keys + i, key)


@triton.jit(do_not_specialize=["nkeys"])
def _winner(Keys, Tree, Result, nkeys, stride, N: tl.constexpr, RULES: tl.constexpr,
            LABELS: tl.constexpr, BLOCK: tl.constexpr):
    block = tl.program_id(0)
    Tree += 7 * block
    Result += 2 * block
    offsets = tl.arange(0, BLOCK)
    indices = block * stride + offsets
    mask = (indices < nkeys) & (offsets < stride)
    key = tl.min(tl.load(Keys + indices, mask, 9223372036854775807), 0)
    valid = key != 9223372036854775807
    label = key % LABELS
    q = key // LABELS
    cost = q // (2 * RULES * RULES)
    child = q % RULES
    root = q // (2 * RULES) % RULES
    slot = tl.where((q // RULES) % 2 == 1, 1, 2)
    slots = tl.arange(0, 8)
    active = (slots < 3) | (slots == 2 * slot + 1) | (slots == 2 * slot + 2)
    values = tl.where(slots == 0, root, tl.where(slots == slot, child, tl.where(active, -2, -1)))
    tl.store(Tree + slots, values, slots < 7)
    tl.store(Result, tl.where(valid, cost, N + 1))
    tl.store(Result + 1, tl.where(valid, label, -1))


def pair_supported(matrices, positive, negative, y, M, *, block_size=None):
    if matrices.ndim != 3 or matrices.shape[1:] != (3, 2) or positive.ndim != 2:
        return False
    rules, n = positive.shape
    return (matrices.is_cuda and matrices.dtype in (torch.int32, torch.int64)
            and positive.shape == negative.shape and positive.dtype == negative.dtype == torch.int8
            and y.ndim == 1 and y.dtype == torch.int64 and len(y) == n
            and all(t.device == matrices.device and t.is_contiguous() for t in (positive, negative, y))
            and 0 < n <= 8192 and 0 < rules and len(matrices) <= 1 << 20
            and (len(matrices) <= 8192 if block_size is None else 0 < block_size <= 8192)
            and 1 <= M <= 8 and (n + 1) * (2 * rules**2) * M**3 <= torch.iinfo(torch.int64).max)


def pair_search(matrices, positive, negative, y, M, *, method="auto", block_size=None):
    """Minimize the key within each block, then take the first block with minimum cost."""
    if not pair_supported(matrices, positive, negative, y, M, block_size=block_size):
        raise ValueError("unsupported exact pair inputs")
    if method not in ("auto", "direct", "hist") or method == "direct" and M > 3:
        raise ValueError("unsupported scoring method")
    rules, n = positive.shape
    nc = 2 * len(matrices)
    if not nc:
        return None, n, None
    keys = matrices.new_empty(nc, dtype=torch.int64)
    stride = nc if block_size is None else min(2 * block_size, nc)
    blocks = triton.cdiv(nc, stride)
    tree = matrices.new_empty((blocks, 7), dtype=torch.int32)
    result = matrices.new_empty((blocks, 2), dtype=torch.int64)
    hist = method == "hist" or method == "auto" and M > 2
    _score[(nc,)](matrices.contiguous(), positive, negative, y, keys, n, rules, M,
                  triton.next_power_of_2(n), triton.next_power_of_2(8 * M),
                  triton.next_power_of_2(M**3), hist)
    _winner[(blocks,)](keys, tree, result, nc, stride, n, rules, M**3, triton.next_power_of_2(stride))
    winner = 0 if blocks == 1 else int(result[:, 0].argmin())
    if result[winner, 0].item() == n + 1:
        return None, n, None
    return tree[winner], result[winner, 0], result[winner, 1]
