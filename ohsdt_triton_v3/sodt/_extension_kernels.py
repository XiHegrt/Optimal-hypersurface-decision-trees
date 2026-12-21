"""Triton routing, compaction, and split insertion for general-K trees."""

import torch
import triton
import triton.language as tl


_MAX_PADDED_TREE_ELEMENTS = 2**24


@triton.jit
def _count_choices(Valid, Counts, CHOICES: tl.constexpr, BLOCK: tl.constexpr):
    combination = tl.program_id(0)
    lanes = tl.arange(0, BLOCK)
    active = tl.load(Valid + combination * CHOICES + lanes, lanes < CHOICES, other=0)
    tl.store(Counts + combination, tl.sum(active.to(tl.int32), 0))


@triton.jit(do_not_specialize=["candidate_batch_stride"])
def _route_and_count(
    Trees, Candidates, OldCounts, Relations, Slots, Valid, Counts, candidate_batch_stride,
    OLD_WIDTH: tl.constexpr, OLD_TREE_SIZE: tl.constexpr, RULES: tl.constexpr,
    CANDIDATE_ROW: tl.constexpr, CANDIDATE_COL: tl.constexpr,
    RELATION_BATCH: tl.constexpr, RELATION_ROW: tl.constexpr, RELATION_COL: tl.constexpr,
    STEPS: tl.constexpr, SLOT_LIMIT: tl.constexpr, BLOCK: tl.constexpr,
):
    combination = tl.program_id(0)
    option = tl.arange(0, BLOCK)
    old_row = option // RULES
    column = option % RULES
    in_bounds = option < OLD_WIDTH * RULES
    count = tl.load(OldCounts + combination)
    valid = in_bounds & (old_row < count)
    slot = tl.full((BLOCK,), 0, tl.int32)

    if STEPS > 0:
        candidate = tl.load(
            Candidates + combination * candidate_batch_stride + old_row * CANDIDATE_ROW
            + column * CANDIDATE_COL,
            valid, other=0,
        )
        tree = Trees + (combination * OLD_WIDTH + old_row) * OLD_TREE_SIZE
        relation = Relations + combination * RELATION_BATCH + candidate * RELATION_COL
        for _ in tl.static_range(STEPS):
            rule = tl.load(tree + slot, valid, other=-1)
            at_leaf = rule < 0
            side = tl.load(relation + tl.maximum(rule, 0) * RELATION_ROW, valid & ~at_leaf, other=0)
            valid = valid & (at_leaf | (side != 0))
            slot = tl.where(valid & (side == 1), 2 * slot + 1, slot)
            slot = tl.where(valid & (side == -1), 2 * slot + 2, slot)

    if SLOT_LIMIT >= 0:
        valid = valid & (slot < SLOT_LIMIT)

    offset = combination * OLD_WIDTH * RULES + option
    tl.store(Slots + offset, slot, in_bounds)
    tl.store(Valid + offset, valid, in_bounds)
    tl.store(Counts + combination, tl.sum(valid.to(tl.int32), 0))


@triton.jit(do_not_specialize=["new_width", "candidate_batch_stride"])
def _pack_extensions(
    Trees, Candidates, Slots, Valid, Counts, NewTrees, NewCandidates,
    new_width, candidate_batch_stride,
    OLD_WIDTH: tl.constexpr, OLD_TREE_SIZE: tl.constexpr, NEW_TREE_SIZE: tl.constexpr,
    RULES: tl.constexpr, CANDIDATE_ROW: tl.constexpr, CANDIDATE_COL: tl.constexpr,
    CHOICE_BLOCK: tl.constexpr, TREE_BLOCK: tl.constexpr, RULE_BLOCK: tl.constexpr,
):
    combination = tl.program_id(0)
    option = tl.arange(0, CHOICE_BLOCK)
    old_choice_offset = combination * OLD_WIDTH * RULES + option
    active = tl.load(Valid + old_choice_offset, option < OLD_WIDTH * RULES, other=0)
    packed_row = tl.cumsum(active.to(tl.int32)) - 1
    old_row = option // RULES
    chosen_column = option % RULES
    chosen_slot = tl.load(Slots + old_choice_offset, active, other=0).to(tl.int32)
    candidate_offset = combination * candidate_batch_stride + old_row * CANDIDATE_ROW
    chosen_rule = tl.load(Candidates + candidate_offset + chosen_column * CANDIDATE_COL, active, other=0)

    tree_column = tl.arange(0, TREE_BLOCK)
    source = (combination * OLD_WIDTH + old_row) * OLD_TREE_SIZE
    old_values = tl.load(
        Trees + source[:, None] + tree_column[None, :],
        active[:, None] & (tree_column[None, :] < OLD_TREE_SIZE), other=-1,
    )
    at_split = tree_column[None, :] == chosen_slot[:, None]
    at_leaf = (tree_column[None, :] == 2 * chosen_slot[:, None] + 1) | (
        tree_column[None, :] == 2 * chosen_slot[:, None] + 2
    )
    values = tl.where(at_split, chosen_rule[:, None], tl.where(at_leaf, -2, old_values))
    output_base = combination * new_width
    output_tree = NewTrees + (output_base + packed_row[:, None]) * NEW_TREE_SIZE + tree_column[None, :]
    tl.store(output_tree, values, active[:, None] & (tree_column[None, :] < NEW_TREE_SIZE))

    count = tl.load(Counts + combination)
    padding = (option >= count) & (option < new_width)
    padded_tree = NewTrees + (output_base + option[:, None]) * NEW_TREE_SIZE + tree_column[None, :]
    tl.store(padded_tree, -1, padding[:, None] & (tree_column[None, :] < NEW_TREE_SIZE))

    if RULES > 1:
        column = tl.arange(0, RULE_BLOCK)
        retained = column[None, :] + (column[None, :] >= chosen_column[:, None]).to(tl.int32)
        real_column = column[None, :] < RULES - 1
        remaining = tl.load(
            Candidates + candidate_offset[:, None] + retained * CANDIDATE_COL,
            active[:, None] & real_column, other=0,
        )
        candidate_out = NewCandidates + (output_base + packed_row[:, None]) * (RULES - 1) + column[None, :]
        tl.store(candidate_out, remaining, active[:, None] & real_column)
        padded_candidates = NewCandidates + (output_base + option[:, None]) * (RULES - 1) + column[None, :]
        tl.store(padded_candidates, 0, padding[:, None] & real_column)


def _supports_packing(trees, choices, tree_size):
    batch_size, _, old_tree_size = trees.shape
    return (
        batch_size > 0 and 0 < choices <= 512
        and 1 <= old_tree_size <= tree_size <= 1023
        and trees.is_contiguous()
        and batch_size * choices * tree_size < 2**31
        and triton.next_power_of_2(choices) * triton.next_power_of_2(tree_size) <= 32768
    )


def _pack(trees, candidates, slots, valid, counts, width, tree_size):
    batch_size, old_width, old_tree_size = trees.shape
    rules = candidates.shape[-1]
    new_trees = trees.new_empty((batch_size, width, tree_size))
    remaining = candidates.new_empty((batch_size, width, rules - 1)) if rules > 1 else candidates
    if width:
        choice_block = triton.next_power_of_2(old_width * rules)
        tree_block = triton.next_power_of_2(tree_size)
        _pack_extensions[(batch_size,)](
            trees, candidates, slots, valid, counts, new_trees, remaining,
            width, candidates.stride(0), old_width, old_tree_size, tree_size, rules,
            candidates.stride(1), candidates.stride(2), choice_block, tree_block,
            triton.next_power_of_2(max(1, rules - 1)),
            num_warps=1 if choice_block * tree_block <= 128 else 4,
        )
    return new_trees, remaining, counts


def extend_trees(trees, candidates, slots, valid, tree_size):
    batch_size, old_width, _ = trees.shape
    choices = old_width * candidates.shape[-1]
    if not (_supports_packing(trees, choices, tree_size) and slots.is_contiguous() and valid.is_contiguous()):
        return None

    choice_block = triton.next_power_of_2(choices)
    counts = trees.new_empty((batch_size,), dtype=torch.int32)
    _count_choices[(batch_size,)](
        valid, counts, choices, choice_block, num_warps=1 if choice_block <= 32 else 4,
    )
    return _pack(trees, candidates, slots, valid, counts, counts.max().item(), tree_size)


def route_and_extend(trees, candidates, counts, relations, num_rules, max_depth, tree_size):
    batch_size, old_width, old_tree_size = trees.shape
    rules = candidates.shape[-1]
    choices = old_width * rules
    if not (_supports_packing(trees, choices, tree_size) and counts.is_contiguous() and 0 <= num_rules <= 12):
        return None

    choice_block = triton.next_power_of_2(choices)
    slots = candidates.new_empty(candidates.shape, dtype=torch.int32)
    valid = candidates.new_empty(candidates.shape, dtype=torch.bool)
    new_counts = trees.new_empty((batch_size,), dtype=torch.int32)
    depth_limit = 2 ** (max_depth + 1) - 1 if num_rules > max_depth else -1
    _route_and_count[(batch_size,)](
        trees, candidates, counts, relations, slots, valid, new_counts, candidates.stride(0),
        old_width, old_tree_size, rules, candidates.stride(1), candidates.stride(2),
        *relations.stride(), num_rules, depth_limit, choice_block,
        num_warps=1 if choice_block <= 32 else 4,
    )
    width = choices if batch_size * choices * tree_size <= _MAX_PADDED_TREE_ELEMENTS else new_counts.max().item()
    return _pack(trees, candidates, slots, valid, new_counts, width, tree_size)
