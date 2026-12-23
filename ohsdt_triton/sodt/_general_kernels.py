"""Triton kernels for partial-tree insertion and leaf scoring."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["size"])
def _route_candidates(
    trees, candidates, counts, relations, slots_out, valid_out, size,
    WIDTH: tl.constexpr, CANDIDATES: tl.constexpr,
    TREE_BATCH: tl.constexpr, TREE_ROW: tl.constexpr, TREE_SLOT: tl.constexpr,
    CANDIDATE_BATCH: tl.constexpr, CANDIDATE_ROW: tl.constexpr, CANDIDATE_COL: tl.constexpr,
    COUNT_STRIDE: tl.constexpr,
    RELATION_BATCH: tl.constexpr, RELATION_ROW: tl.constexpr, RELATION_COL: tl.constexpr,
    STEPS: tl.constexpr, SLOT_LIMIT: tl.constexpr, BLOCK: tl.constexpr,
):
    indices = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_bounds = indices < size
    row_id = indices // CANDIDATES
    batch_id = (row_id // WIDTH).to(tl.int64)
    row = row_id % WIDTH
    column = indices % CANDIDATES
    count = tl.load(counts + batch_id * COUNT_STRIDE, in_bounds, other=0)
    valid = in_bounds & (row < count)
    slot = tl.full((BLOCK,), 0, tl.int32)

    if STEPS > 0:
        candidate = tl.load(
            candidates + batch_id * CANDIDATE_BATCH
            + row * CANDIDATE_ROW + column * CANDIDATE_COL,
            in_bounds, other=0,
        )
        tree = trees + batch_id * TREE_BATCH + row * TREE_ROW
        relation = relations + batch_id * RELATION_BATCH + candidate * RELATION_COL
        for _ in tl.static_range(STEPS):
            rule = tl.load(tree + slot * TREE_SLOT, valid, other=-1)
            at_leaf = rule < 0
            side = tl.load(relation + tl.maximum(rule, 0) * RELATION_ROW,
                           valid & ~at_leaf, other=0)
            valid = valid & (at_leaf | (side != 0))
            slot = tl.where(valid & (side == 1), 2 * slot + 1, slot)
            slot = tl.where(valid & (side == -1), 2 * slot + 2, slot)

    if SLOT_LIMIT >= 0:
        valid = valid & (slot < SLOT_LIMIT)
    tl.store(slots_out + indices, slot, in_bounds)
    tl.store(valid_out + indices, valid, in_bounds)


def route_candidates(trees, candidates, counts, relations, num_rules, max_depth):
    size = candidates.numel()
    slots = torch.empty(candidates.shape, dtype=torch.long, device=trees.device)
    valid = torch.empty(candidates.shape, dtype=torch.bool, device=trees.device)
    block = 256
    limit = 2 ** (max_depth + 1) - 1 if num_rules > max_depth else -1
    _route_candidates[(triton.cdiv(size, block),)](
        trees, candidates, counts, relations, slots, valid, size,
        candidates.shape[1], candidates.shape[2], *trees.stride(), *candidates.stride(),
        counts.stride(0), *relations.stride(), num_rules, limit, block,
    )
    return slots, valid
