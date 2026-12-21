import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["start", "width", "offset", "length"])
def _pair_filter(
    definitions, assignments, pairs, keep, start, width, offset, length,
    dimension: tl.constexpr, samples: tl.constexpr,
    pair_block: tl.constexpr, definition_block: tl.constexpr,
):
    pairing = tl.program_id(0) * pair_block + tl.arange(0, pair_block)
    flat = pairing + offset
    old = flat % width
    new = start + flat // width
    in_range = pairing < length
    valid = in_range & (old < new)
    columns = tl.arange(0, definition_block)
    gather = valid[:, None] & (columns[None, :] < dimension)

    old_offset = old[:, None].to(tl.int64)
    new_offset = new[:, None].to(tl.int64)
    old_samples = tl.load(definitions + old_offset * dimension + columns[None, :], gather, other=0)
    new_samples = tl.load(definitions + new_offset * dimension + columns[None, :], gather, other=0)
    row = tl.load(assignments + new_offset * samples + old_samples, gather, other=0)
    col = tl.load(assignments + old_offset * samples + new_samples, gather, other=0)

    row_sum = tl.sum(row.to(tl.int32), 1)
    col_sum = tl.sum(col.to(tl.int32), 1)
    row_is_ancestor = tl.abs(row_sum) >= tl.sum((row != 0).to(tl.int32), 1)
    col_is_ancestor = tl.abs(col_sum) >= tl.sum((col != 0).to(tl.int32), 1)
    survives = valid & (row_is_ancestor | col_is_ancestor)
    row_sign = (row_sum > 0).to(tl.int32) - (row_sum < 0).to(tl.int32)
    col_sign = (col_sum > 0).to(tl.int32) - (col_sum < 0).to(tl.int32)

    destination = pairs + pairing.to(tl.int64) * 6
    tl.store(destination, old, survives)
    tl.store(destination + 1, new, survives)
    tl.store(destination + 2, 0, survives)
    tl.store(destination + 3, col_sign, survives)
    tl.store(destination + 4, row_sign, survives)
    tl.store(destination + 5, 0, survives)
    tl.store(keep + pairing, survives, in_range)


def pair_chunk(definitions, assignments, start, width, offset, length):
    """Build and compact one ordered tile of two-split ancestry matrices."""
    pairs = torch.empty((length, 3, 2), dtype=torch.int32, device=assignments.device)
    keep = torch.empty(length, dtype=torch.bool, device=assignments.device)
    dimension = definitions.shape[1]
    definition_block = triton.next_power_of_2(dimension)
    pair_block = max(8, 256 // definition_block)
    _pair_filter[(triton.cdiv(length, pair_block),)](
        definitions, assignments, pairs, keep, start, width, offset, length,
        dimension, assignments.shape[1], pair_block, definition_block,
    )
    return pairs[keep]
