"""Score packed reachable masks under a strict minimum leaf size."""

import torch
import triton
import triton.language as tl

from . import _route_dp, direct
from .reachable import score_trees


def supports(M, H):
    return 1 <= H <= 8 and 1 <= M <= 8


@triton.jit
def _highest_bit(x):
    return tl.inline_asm_elementwise("bfind.u32 $0, $1;", constraints="=r,r", args=[x],
                                     dtype=tl.int32, is_pure=True, pack=1)


@triton.jit
def _popcount(x):
    return tl.inline_asm_elementwise("popc.b32 $0, $1;", constraints="=r,r", args=[x],
                                     dtype=tl.int32, is_pure=True, pack=1)


@triton.jit
def _prepare(Masks, Labels, Fixed, Options, MovableY, Amount,
             N: tl.constexpr, MP: tl.constexpr, BINS: tl.constexpr,
             LIMIT: tl.constexpr, BLOCK: tl.constexpr):
    tree = tl.program_id(0)
    sample = tl.arange(0, BLOCK)
    hist = tl.full((BINS,), 0, tl.int32)
    base = tl.full((), 0, tl.int32)
    empty = tl.full((), 0, tl.int32)
    ignored = tl.full((), 0, tl.int32)
    for block in range(tl.cdiv(N, BLOCK)):
        index = sample + block * BLOCK
        mask = tl.load(Masks + tree.to(tl.int64) * N + index, index < N, other=0)
        cls = tl.load(Labels + index, index < N, other=0).to(tl.int32)
        fixed = (mask != 0) & ((mask & (mask - 1)) == 0)
        movable = (mask & (mask - 1)) != 0
        empty += tl.sum(((index < N) & (mask == 0)).to(tl.int32), axis=0)
        key = _highest_bit(mask) * MP + cls
        hist += tl.histogram(tl.where(fixed, key, 0), BINS)
        ignored += tl.sum((~fixed).to(tl.int32), axis=0)
        slot = base + tl.cumsum(movable.to(tl.int32)) - 1
        where = movable & (slot < LIMIT)
        offset = tree.to(tl.int64) * LIMIT + slot
        tl.store(Options + offset, mask, where)
        tl.store(MovableY + offset, cls, where)
        base += tl.sum(movable.to(tl.int32), axis=0)
    bins = tl.arange(0, BINS)
    hist -= tl.where(bins == 0, ignored, 0)
    tl.store(Fixed + tree.to(tl.int64) * BINS + bins, hist)
    tl.store(Amount + tree, tl.where(empty > 0, -1, base))


@triton.jit
def _score_satisfied(Masks, Labels, Fixed, Amount, Costs, Rows,
                     N: tl.constexpr, M: tl.constexpr, H: tl.constexpr, MP: tl.constexpr,
                     HP: tl.constexpr, MIN_SIZE: tl.constexpr, A: tl.constexpr, B: tl.constexpr):
    tree = tl.program_id(0)
    bins = tl.arange(0, HP * MP)
    fixed = tl.load(Fixed + tree * HP * MP + bins)
    sizes = tl.sum(tl.reshape(fixed, (HP, MP)), 1)
    needs = tl.max(((tl.arange(0, HP) < H) & (sizes < MIN_SIZE)).to(tl.int32), 0)
    if (tl.load(Amount + tree) >= 0) & (needs == 0):
        # The fixed samples alone satisfy every quota. Use one label group.
        direct._scores(Masks, Labels, Costs, Costs, Rows, N, H, M, M ** H, 1, A, B)
        tl.store(Amount + tree, -2)


@triton.jit
def _routes(Fixed, Options, MovableY, Amount, Costs, Rows,
            N: tl.constexpr, M: tl.constexpr, H: tl.constexpr, MP: tl.constexpr,
            HP: tl.constexpr, LIMIT: tl.constexpr, MAX_ROUTES: tl.constexpr,
            MIN_SIZE: tl.constexpr, B: tl.constexpr):
    tree = tl.program_id(0)
    movable = tl.load(Amount + tree)
    if movable == -2:
        return
    codes = tl.arange(0, HP * MP)
    leaves = tl.arange(0, HP)
    routes = tl.full((), 1, tl.int32)
    if (movable >= 0) & (movable <= LIMIT):
        for k in range(movable):
            mask = tl.load(Options + tree.to(tl.int64) * LIMIT + k)
            routes = tl.minimum(routes * _popcount(mask), MAX_ROUTES + 1)
    if movable < 0:
        tl.store(Costs + tree, N + 1)
        tl.store(Rows + tree, -1)
    elif (movable > LIMIT) | (routes > MAX_ROUTES):
        # Mark these rows for dynamic programming.
        tl.store(Costs + tree, N + 1)
        tl.store(Rows + tree, -2)
    else:
        fixed = tl.load(Fixed + tree.to(tl.int64) * HP * MP + codes)
        strides = tl.full((HP,), 0, tl.int32)
        for i in tl.static_range(H):
            strides = tl.where(leaves == i, M ** (H - 1 - i), strides)
        order = tl.arange(0, B)
        best = tl.full((), 9223372036854775807, tl.int64)
        for group in range(tl.cdiv(routes, B)):
            rows = group * B + order
            rem = rows
            counts = tl.broadcast_to(fixed[None, :], (B, HP * MP))
            for k in range(movable):
                offset = tree.to(tl.int64) * LIMIT + k
                mask = tl.load(Options + offset)
                cls = tl.load(MovableY + offset)
                num = _popcount(mask)
                which = rem % num
                rem = rem // num
                bits = tl.full((B,), 0, tl.int32) + mask
                for s in tl.static_range(H - 1):
                    bits = tl.where(s < which, bits & (bits - 1), bits)
                leaf = _highest_bit(bits & -bits)
                code = leaf * MP + cls
                counts += (code[:, None] == codes[None, :]).to(tl.int32)
            bins = tl.reshape(counts, (B, HP, MP))
            size = tl.sum(bins, axis=2)
            correct, labels = tl.max(bins, axis=2, return_indices=True)
            error = N - tl.sum(correct, axis=1)
            label = tl.sum(labels * strides[None, :], axis=1)
            valid = tl.min(((size >= MIN_SIZE) | (leaves >= H)[None, :]).to(tl.int32), axis=1)
            key = error.to(tl.int64) * (M ** H) + label
            best = tl.minimum(best, tl.min(tl.where((valid != 0) & (rows < routes), key,
                                                    9223372036854775807), axis=0))
        feasible = best != 9223372036854775807
        tl.store(Costs + tree, tl.where(feasible, best // (M ** H), N + 1))
        tl.store(Rows + tree, tl.where(feasible, best % (M ** H), -1))


def _reference(masks, y, M, H, nmin, indices, costs, rows):
    bits = torch.arange(H, device=masks.device)[:, None]
    for tree in indices:
        reachable = ((masks[tree][None, :] >> bits) & 1).bool()
        cost, row = score_trees(reachable[None], y, None, M, N_min=nmin)
        costs[tree], rows[tree] = cost[0], row[0]


def score_masks(masks, y, M, H, N_min):
    """Return each tree's exact feasible cost and smallest minimizing Cartesian row."""
    if (not isinstance(N_min, int) or not masks.is_cuda or not masks.is_contiguous()
            or masks.dtype != torch.int32 or masks.ndim != 2 or masks.device != y.device
            or y.ndim != 1 or not y.is_contiguous() or y.dtype != torch.int64
            or masks.size(1) != y.numel() or M < 1 or not 1 <= H <= 30):
        raise ValueError("expected packed CUDA int32 masks, int64 labels, and integer N_min")
    trees, samples = masks.shape
    result = torch.empty((2, trees), dtype=torch.int64, device=y.device)
    costs, rows = result.unbind()
    if not trees:
        return costs, rows
    if samples < H * (N_min + 1):
        return costs.fill_(samples + 1), rows.fill_(-1)
    if not samples:
        result.zero_()
        return costs, rows
    if not supports(M, H):
        _reference(masks, y, M, H, N_min, range(trees), costs, rows)
        return costs, rows
    hp, mp = triton.next_power_of_2(H), triton.next_power_of_2(M)
    limit = 12
    fixed = torch.empty((trees, hp * mp), device=y.device, dtype=torch.int32)
    movable = fixed.new_empty((2, trees, limit))
    options, movable_y = movable.unbind()
    amount = fixed.new_empty(trees)
    _prepare[(trees,)](masks, y, fixed, options, movable_y, amount, samples, mp, hp * mp,
                       limit, min(triton.next_power_of_2(samples), 1024))
    if M ** H <= 64:
        _score_satisfied[(trees, 1)](
            masks, y, fixed, amount, costs, rows, samples, M, H, mp, hp, N_min + 1,
            triton.next_power_of_2(M ** H), min(triton.next_power_of_2(samples), 256),
            num_warps=1,
        )
    _routes[(trees,)](fixed, options, movable_y, amount, costs, rows, samples, M, H, mp, hp,
                      limit, 4096, N_min + 1, 32)
    fallback = torch.where(rows == -2)[0]
    if fallback.numel():
        if M ** H <= 64 and 0 <= N_min and (N_min + 2) ** H <= 256:
            # Only the oversized route sets need all movable samples packed.
            count = len(fallback)
            packed = masks.index_select(0, fallback)
            options, movable_y = fixed.new_empty((2, count, samples)).unbind()
            _prepare[(count,)](packed, y, fixed, options, movable_y, amount, samples, mp, hp * mp,
                               samples, min(triton.next_power_of_2(samples), 1024))
            errors, labels = _route_dp.solve(fixed, options, movable_y, amount, M, H, N_min + 1)
            costs.index_copy_(0, fallback, errors)
            rows.index_copy_(0, fallback, labels)
        else:
            _reference(masks, y, M, H, N_min, fallback.tolist(), costs, rows)
    return costs, rows
