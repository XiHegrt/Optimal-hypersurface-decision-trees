"""Exact minimum-leaf-size scoring for trees with many movable samples."""

import triton
import triton.language as tl


@triton.jit
def _part(s0, s1, s2, s3, s4, s5, s6, s7, index: tl.constexpr):
    if index == 0:
        return s0
    if index == 1:
        return s1
    if index == 2:
        return s2
    if index == 3:
        return s3
    if index == 4:
        return s4
    if index == 5:
        return s5
    if index == 6:
        return s6
    return s7


@triton.jit
def _predecessor(s0, s1, s2, s3, s4, s5, s6, s7, lane, PART: tl.constexpr, STRIDE: tl.constexpr, RADIX: tl.constexpr):
    # Each base-RADIX digit is a remaining leaf quota. Assigning a sample
    # to this leaf decreases its digit by one, saturating at zero.
    if (PART + 1) * 32 <= STRIDE:
        return _part(s0, s1, s2, s3, s4, s5, s6, s7, PART)
    else:
        if STRIDE % 32 == 0:
            value = _part(s0, s1, s2, s3, s4, s5, s6, s7, PART - STRIDE // 32)
        else:
            source = (lane - STRIDE) & 31
            value = _shuffle(_part(s0, s1, s2, s3, s4, s5, s6, s7, PART - STRIDE // 32), source)
            if PART > STRIDE // 32:
                previous = _shuffle(_part(s0, s1, s2, s3, s4, s5, s6, s7, PART - STRIDE // 32 - 1), source)
                value = tl.where(lane < STRIDE % 32, previous, value)
        digit = (lane + PART * 32) // STRIDE % RADIX
        return tl.where(digit == 0, _part(s0, s1, s2, s3, s4, s5, s6, s7, PART), value)


@triton.jit
def _shuffle(value, source):
    # All 32 lanes must participate, even when a lane keeps its own value.
    # A pure shuffle can be hoisted into divergent branches by LLVM.
    return tl.inline_asm_elementwise(
        "shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;",
        constraints="=r,r,r", args=[value, source], dtype=tl.int32, is_pure=False, pack=1,
    )


@triton.jit
def _advance(s0, s1, s2, s3, s4, s5, s6, s7, lane, options, cls, label, PART: tl.constexpr, N: tl.constexpr,
             H: tl.constexpr, M: tl.constexpr, RADIX: tl.constexpr):
    best = tl.full((32,), N + 1, tl.int32)
    for leaf in tl.static_range(H):
        before = _predecessor(s0, s1, s2, s3, s4, s5, s6, s7, lane, PART, RADIX ** leaf, RADIX)
        error = (label // (M ** (H - 1 - leaf)) % M != cls).to(tl.int32)
        best = tl.where((options & (1 << leaf)) != 0, tl.minimum(best, before + error), best)
    return best


@triton.jit
def _solve(Fixed, Options, Classes, Amount, Values, N: tl.constexpr, H: tl.constexpr,
           M: tl.constexpr, HP: tl.constexpr, MP: tl.constexpr, MIN_SIZE: tl.constexpr,
           PARTS: tl.constexpr):
    # One warp per (tree, leaf labeling), with up to eight states per lane.
    tree = tl.program_id(0)
    label = tl.program_id(1)
    movable = tl.load(Amount + tree)
    fixed_error = tl.full((), 0, tl.int32)
    target = tl.full((), 0, tl.int32)
    for leaf in tl.static_range(H):
        offset = tree * HP * MP + leaf * MP
        size = tl.full((), 0, tl.int32)
        for c in tl.static_range(M):
            size += tl.load(Fixed + offset + c)
        predicted = label // (M ** (H - 1 - leaf)) % M
        fixed_error += size - tl.load(Fixed + offset + predicted)
        target += tl.maximum(0, MIN_SIZE - size) * ((MIN_SIZE + 1) ** leaf)

    # Triton 3.2 requires individual tensors as loop-carried values.
    lane = tl.arange(0, 32)
    zero = tl.where(lane == 0, 0, N + 1)
    unreachable = tl.full((32,), N + 1, tl.int32)
    s0, s1, s2, s3 = zero, unreachable, unreachable, unreachable
    s4, s5, s6, s7 = unreachable, unreachable, unreachable, unreachable
    for k in range(movable):
        index = tree.to(tl.int64) * N + k
        options = tl.load(Options + index)
        cls = tl.load(Classes + index)
        # All predecessors are at or below the target state. Update high parts first.
        if PARTS > 7:
            s7 = _advance(s0, s1, s2, s3, s4, s5, s6, s7, lane, options, cls, label, 7, N, H, M, MIN_SIZE + 1)
        if PARTS > 6:
            s6 = _advance(s0, s1, s2, s3, s4, s5, s6, s7, lane, options, cls, label, 6, N, H, M, MIN_SIZE + 1)
        if PARTS > 5:
            s5 = _advance(s0, s1, s2, s3, s4, s5, s6, s7, lane, options, cls, label, 5, N, H, M, MIN_SIZE + 1)
        if PARTS > 4:
            s4 = _advance(s0, s1, s2, s3, s4, s5, s6, s7, lane, options, cls, label, 4, N, H, M, MIN_SIZE + 1)
        if PARTS > 3:
            s3 = _advance(s0, s1, s2, s3, s4, s5, s6, s7, lane, options, cls, label, 3, N, H, M, MIN_SIZE + 1)
        if PARTS > 2:
            s2 = _advance(s0, s1, s2, s3, s4, s5, s6, s7, lane, options, cls, label, 2, N, H, M, MIN_SIZE + 1)
        if PARTS > 1:
            s1 = _advance(s0, s1, s2, s3, s4, s5, s6, s7, lane, options, cls, label, 1, N, H, M, MIN_SIZE + 1)
        s0 = _advance(s0, s1, s2, s3, s4, s5, s6, s7, lane, options, cls, label, 0, N, H, M, MIN_SIZE + 1)

    value = unreachable
    for part in tl.static_range(PARTS):
        value = tl.where(lane + 32 * part == target, _part(s0, s1, s2, s3, s4, s5, s6, s7, part), value)
    cost = tl.minimum(fixed_error + tl.min(value, 0), N + 1)
    tl.store(Values + tree * (M ** H) + label, cost)


def solve(fixed, options, classes, amount, num_classes, leaves, min_size):
    trees, samples = options.shape
    labels = num_classes ** leaves
    parts = triton.cdiv((min_size + 1) ** leaves, 32)
    values = fixed.new_empty((trees, labels))
    _solve[(trees, labels)](
        fixed, options, classes, amount, values, samples, leaves, num_classes,
        triton.next_power_of_2(leaves), triton.next_power_of_2(num_classes), min_size,
        parts, num_warps=1,
    )
    costs, rows = values.min(dim=1)
    return costs.long(), rows.masked_fill(costs > samples, -1)
