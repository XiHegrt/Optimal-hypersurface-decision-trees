import torch
import triton
import triton.language as tl

from ._relation_kernels import pair_relations


@triton.jit(do_not_specialize=["start", "width", "offset", "length"])
def _pair_filter(
    indices, assignments, pairs, keep, start, width, offset, length,
    dimension: tl.constexpr, samples: tl.constexpr,
    pair_block: tl.constexpr, definition_block: tl.constexpr, omitted: tl.constexpr,
):
    pairing = tl.program_id(0) * pair_block + tl.arange(0, pair_block)
    flat = pairing + offset
    old = flat % width
    new = start + flat // width
    in_range = pairing < length
    valid = in_range & (old < new)
    row_sum, col_sum, row_is_ancestor, col_is_ancestor = pair_relations(
        indices, assignments, old, new, valid, dimension, samples, definition_block, omitted,
    )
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


def pair_chunk(definitions, assignments, start, width, offset, length, *, omitted=None):
    """Build and compact one ordered tile of two-split ancestry matrices."""
    pairs = torch.empty((length, 3, 2), dtype=torch.int32, device=assignments.device)
    keep = torch.empty(length, dtype=torch.bool, device=assignments.device)
    indices = definitions if omitted is None else omitted
    dimension = indices.shape[1]
    definition_block = triton.next_power_of_2(dimension)
    pair_block = max(8, 256 // definition_block)
    _pair_filter[(triton.cdiv(length, pair_block),)](
        indices, assignments, pairs, keep, start, width, offset, length,
        dimension, assignments.shape[1], pair_block, definition_block, omitted is not None,
    )
    return pairs[keep]
