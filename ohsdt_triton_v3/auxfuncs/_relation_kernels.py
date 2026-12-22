"""Directional ancestry relations shared by pair and larger-tree kernels."""

import triton
import triton.language as tl


@triton.jit
def pair_relations(
    indices, assignments, old, new, valid,
    width: tl.constexpr, samples: tl.constexpr, block: tl.constexpr, omitted: tl.constexpr,
):
    columns = tl.arange(0, block)
    mask = valid[:, None] & (columns[None, :] < width)
    old_offset = old[:, None].to(tl.int64)
    new_offset = new[:, None].to(tl.int64)
    old_points = tl.load(indices + old_offset * width + columns[None, :], mask, other=0)
    new_points = tl.load(indices + new_offset * width + columns[None, :], mask, other=0)
    if omitted and width == 1:
        # Distinct rules omit distinct points. One sign is always one-sided.
        row = tl.load(assignments + new_offset * samples + new_points, mask, other=0)
        col = tl.load(assignments + old_offset * samples + old_points, mask, other=0)
        return tl.sum(row.to(tl.int32), 1), tl.sum(col.to(tl.int32), 1), valid, valid
    if omitted:
        # Defining points score zero on their own rule. Only points omitted
        # by one rule and defined by the other contribute to its direction.
        shared = (new_points[:, :, None] == old_points[:, None, :]).to(tl.int32)
        row_mask = mask & (tl.sum(shared, 2) == 0)
        col_mask = mask & (tl.sum(shared, 1) == 0)
        row = tl.load(assignments + new_offset * samples + new_points, row_mask, other=0)
        col = tl.load(assignments + old_offset * samples + old_points, col_mask, other=0)
    else:
        row = tl.load(assignments + new_offset * samples + old_points, mask, other=0)
        col = tl.load(assignments + old_offset * samples + new_points, mask, other=0)

    row_sum = tl.sum(row.to(tl.int32), 1)
    col_sum = tl.sum(col.to(tl.int32), 1)
    row_one_side = tl.abs(row_sum) >= tl.sum((row != 0).to(tl.int32), 1)
    col_one_side = tl.abs(col_sum) >= tl.sum((col != 0).to(tl.int32), 1)
    return row_sum, col_sum, row_one_side, col_one_side
