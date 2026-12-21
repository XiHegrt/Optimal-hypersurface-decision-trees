"""Stage-batched ancestry growth for trees with at least three splits."""

import torch
import triton
import triton.language as tl

MAX_RELATION_BYTES = 8 * 1024**2
MAX_UNFILTERED_BYTES = 8 * 1024**2


@triton.jit(do_not_specialize=["start", "width", "count"])
def _build_relations(
    definitions, assignments, relations, start, width, count,
    dimension: tl.constexpr, samples: tl.constexpr,
    pair_block: tl.constexpr, definition_block: tl.constexpr,
):
    index = tl.program_id(0) * pair_block + tl.arange(0, pair_block)
    old = index % width
    new = start + index // width
    columns = tl.arange(0, definition_block)
    pairs_in_range = index < count
    mask = (pairs_in_range & (old < new))[:, None] & (columns[None, :] < dimension)
    old64 = old[:, None].to(tl.int64)
    new64 = new[:, None].to(tl.int64)
    old_columns = tl.load(definitions + old64 * dimension + columns[None, :], mask, other=0)
    new_columns = tl.load(definitions + new64 * dimension + columns[None, :], mask, other=0)
    row = tl.load(assignments + new64 * samples + old_columns, mask, other=0).to(tl.int32)
    col = tl.load(assignments + old64 * samples + new_columns, mask, other=0).to(tl.int32)
    row_sum = tl.sum(row, 1)
    col_sum = tl.sum(col, 1)
    row_one_side = tl.abs(row_sum) >= tl.sum((row != 0).to(tl.int32), 1)
    col_one_side = tl.abs(col_sum) >= tl.sum((col != 0).to(tl.int32), 1)

    # The low and high three bits hold the two directional relations.
    # Two bits encode sign + 1. The third records the unsplit side test;
    # sign alone cannot distinguish a split with an uneven crossing.
    row_sign = tl.where(row_sum < 0, 0, tl.where(row_sum > 0, 2, 1))
    col_sign = tl.where(col_sum < 0, 0, tl.where(col_sum > 0, 2, 1))
    encoded = (row_sign + 4 * row_one_side.to(tl.int32)
               + 8 * col_sign + 32 * col_one_side.to(tl.int32))
    tl.store(relations + index, encoded, pairs_in_range)


@triton.jit(do_not_specialize=["start", "width", "prefix_count", "offset", "length"])
def _filter_extensions(
    prefixes, relations, output, kept, start, width, prefix_count, offset, length,
    splits: tl.constexpr, row_block: tl.constexpr,
    split_block: tl.constexpr, entry_block: tl.constexpr,
):
    candidate = tl.program_id(0) * row_block + tl.arange(0, row_block)
    flat = offset + candidate.to(tl.int64)
    prefix_index = flat % prefix_count
    rule_index = flat // prefix_count
    new_rule = start + rule_index
    in_range = candidate < length

    prefix = prefixes + prefix_index * ((splits + 1) * splits)
    last = tl.load(prefix + splits - 1, in_range, other=0)
    eligible = in_range & (last < new_rule)
    relation_base = relations + rule_index * width

    prefix_slot = tl.arange(0, split_block)
    prefix_mask = eligible[:, None] & (prefix_slot[None, :] < splits)
    prefix_rule = tl.load(prefix[:, None] + prefix_slot[None, :], prefix_mask, other=0)
    flags = tl.load(relation_base[:, None] + prefix_rule, prefix_mask, other=36)
    row_ok = tl.sum(((flags & 4) == 0).to(tl.int32), 1) == 0
    col_ok = tl.sum(((flags & 32) == 0).to(tl.int32), 1) == 0
    keep = eligible & (row_ok | col_ok)
    tl.store(kept + candidate, keep, in_range)

    entry = tl.arange(0, entry_block)
    row = entry // (splits + 1)
    column = entry % (splits + 1)
    copied = (row <= splits) & (column < splits)
    new_col = (row > 0) & (row <= splits) & (column == splits)
    new_row = (row == splits + 1) & (column < splits)
    copied_value = tl.load(
        prefix[:, None] + row[None, :] * splits + column[None, :],
        keep[:, None] & copied[None, :], other=0,
    )
    which_rule = tl.where(new_col, row - 1, column)
    edge = new_col | new_row
    edge_rule = tl.load(prefix[:, None] + which_rule[None, :], keep[:, None] & edge[None, :], other=0)
    edge_relation = tl.load(relation_base[:, None] + edge_rule, keep[:, None] & edge[None, :], other=0)
    row_sign = (edge_relation.to(tl.int32) & 3) - 1
    col_sign = ((edge_relation.to(tl.int32) >> 3) & 3) - 1
    value = tl.where(new_row[None, :], row_sign, copied_value)
    value = tl.where(new_col[None, :], col_sign, value)
    value = tl.where(((row == 0) & (column == splits))[None, :], new_rule[:, None], value)
    destination = output + candidate[:, None].to(tl.int64) * ((splits + 2) * (splits + 1)) + entry[None, :]
    tl.store(destination, value, keep[:, None] & (row[None, :] < splits + 2))


def _grow_epoch(configurations, start, stop, definitions, assignments, block_size):
    device = assignments.device
    singletons = torch.zeros((stop, 2, 1), dtype=torch.int32, device=device)
    singletons[:, 0, 0] = torch.arange(stop, dtype=torch.int32, device=device)
    configurations[1] = singletons

    relation_count = (stop - start) * stop
    relations = torch.empty(relation_count, dtype=torch.uint8, device=device)
    dimension = definitions.shape[1]
    definition_block = triton.next_power_of_2(dimension)
    pair_block = max(8, 256 // definition_block)
    _build_relations[(triton.cdiv(relation_count, pair_block),)](
        definitions, assignments, relations, start, stop, relation_count,
        dimension, assignments.shape[1], pair_block, definition_block,
    )

    # Grow sizes in ascending order so each size can use prefixes formed by
    # earlier rules in this epoch. Compaction preserves new-rule and prefix order.
    for k in range(1, len(configurations) - 1):
        prefix = configurations[k].to(device).contiguous()
        if not len(prefix):
            break
        complete = k + 1 == len(configurations) - 1
        outputs = []
        if not complete and configurations[k + 1].numel():
            outputs.append(configurations[k + 1].to(device))
        count = (stop - start) * len(prefix)
        entries = (k + 2) * (k + 1)
        entries_block = triton.next_power_of_2(entries)
        rows_per_kernel_block = max(4, 256 // entries_block)
        # Bound unfiltered temporaries while honoring the supplied block size.
        tile = min(block_size, max(1, MAX_UNFILTERED_BYTES // (4 * entries)))
        for offset in range(0, count, tile):
            length = min(tile, count - offset)
            expanded = torch.empty((length, k + 2, k + 1), dtype=torch.int32, device=device)
            keep = torch.empty(length, dtype=torch.bool, device=device)
            _filter_extensions[(triton.cdiv(length, rows_per_kernel_block),)](
                prefix, relations, expanded, keep, start, stop, len(prefix), offset, length, k,
                rows_per_kernel_block, triton.next_power_of_2(k), entries_block,
            )
            kept = expanded[keep]
            if kept.numel():
                if complete:
                    yield kept
                else:
                    outputs.append(kept)
        if outputs:
            configurations[k + 1] = outputs[0] if len(outputs) == 1 else torch.cat(outputs)


def grow_configurations(configurations, start, stop, definitions, assignments, block_size):
    """Grow one stage while bounding the temporary table of rule relations."""
    # Restrict large stages to smaller rule ranges. This avoids extending
    # prefixes with rules preceding their last index, while preserving order.
    epoch_size = min(max(1, MAX_RELATION_BYTES // stop), max(64, (stop - start + 7) // 8))
    for first in range(start, stop, epoch_size):
        yield from _grow_epoch(configurations, first, min(first + epoch_size, stop), definitions, assignments, block_size)
