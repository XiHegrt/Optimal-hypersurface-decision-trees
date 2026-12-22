from functools import partial

import torch

from .._triton import load_kernels


_CONFIG_BUFFER_BYTES = 8 * 1024**2


def _ancestry(assignments):
    sums = assignments.sum(dim=-1)
    one_side = sums.abs() >= (assignments != 0).sum(dim=-1)
    return sums.sign(), one_side.all(dim=-1)


def upd_ar_with_filt_GPU(nc_arMats, a, cs, hyper_asgns):
    """Compute the new ancestry row and column and the legacy pruning mask."""
    combinations = nc_arMats[:, 0, :].long().to(cs.device)
    row, new_rule_is_ancestor = _ancestry(hyper_asgns[a][cs[combinations]])
    col, old_rules_are_ancestors = _ancestry(hyper_asgns[combinations[..., None], cs[a]])
    keep = (new_rule_is_ancestor | old_rules_are_ancestors).cpu()
    count = keep.sum()
    if count == 0:
        return count, None, None, None
    return count, keep, col, row


def upd_array_filt_GPU(a, ncs, cs, hyper_asgns, block_size_ncs):
    """Append a rule to the surviving configurations and extend their ancestry matrices."""
    if not ncs.numel():
        return ncs

    size, _, K = ncs.shape
    block_size = size if hyper_asgns.device.type == "cpu" else int(block_size_ncs)
    extensions = []
    for block in ncs.split(block_size):
        count, keep, column, row = upd_ar_with_filt_GPU(block, a, cs, hyper_asgns)
        if not count:
            continue
        extension = torch.zeros((int(count), K + 2, K + 1), dtype=torch.int32)
        extension[:, :-1, :-1] = block[keep]
        extension[:, 0, -1] = a
        extension[:, 1:-1, -1] = column[keep]
        extension[:, -1, :-1] = row[keep]
        extensions.append(extension)

    if not extensions:
        return torch.empty((0, K + 2, K + 1), dtype=torch.int32)
    return extensions[0] if len(extensions) == 1 else torch.cat(extensions)


def _singletons(start, stop):
    singletons = torch.zeros((stop - start, 2, 1), dtype=torch.int32)
    singletons[:, 0, 0] = torch.arange(start, stop, dtype=torch.int32)
    return singletons


def _pair_chunk_torch(definitions, assignments, start, width, offset, length):
    indices = torch.arange(offset, offset + length, device=assignments.device)
    old = indices % width
    new = start + indices // width
    row = assignments[new[:, None], definitions[old]]
    col = assignments[old[:, None], definitions[new]]
    row_sum = row.sum(dim=1, dtype=torch.int32)
    col_sum = col.sum(dim=1, dtype=torch.int32)
    row_is_ancestor = row_sum.abs() >= (row != 0).sum(dim=1, dtype=torch.int32)
    col_is_ancestor = col_sum.abs() >= (col != 0).sum(dim=1, dtype=torch.int32)
    keep = (old < new) & (row_is_ancestor | col_is_ancestor)
    zeros = torch.zeros_like(row_sum)
    pairs = torch.stack(
        (old.int(), new.int(), zeros, col_sum.sign(), row_sum.sign(), zeros), dim=1,
    )
    return pairs[keep].reshape(-1, 3, 2)


def _grow_pairs(configurations, start, stop, definitions, assignments, block_size, *, omitted=None):
    # Enumerate a rectangular tile in new-rule order and then old-rule order.
    # Removing old >= new keeps the legacy order and SODT block boundaries.
    width = stop - 1
    pair_count = (stop - start) * width
    pair_chunk = _pair_chunk_torch
    indices = definitions if omitted is None else omitted
    if (
        0 < pair_count <= 2**31 - 1 and 1 <= indices.shape[1] <= 256
        and indices.dtype in (torch.int32, torch.int64)
        and assignments.dtype == torch.int8
        and indices.is_contiguous() and assignments.is_contiguous()
    ):
        kernels = load_kernels("._pair_kernels", __package__, assignments.device)
        if kernels is not None:
            pair_chunk = partial(kernels.pair_chunk, omitted=omitted)

    block_size = min(block_size, _CONFIG_BUFFER_BYTES // (3 * 2 * 4))
    for offset in range(0, pair_count, block_size):
        rows = pair_chunk(
            definitions, assignments, start, width, offset, min(block_size, pair_count - offset),
        )
        if rows.numel():
            yield rows
    configurations[1] = _singletons(0, stop)


def _grow_incrementally(configurations, start, stop, definitions, assignments, block_size):
    previous_count = len(configurations[1])
    singletons = torch.cat((configurations[1], _singletons(start, stop)))
    last_size = len(configurations) - 1
    if last_size == 1:
        yield singletons
        return

    for rule in range(start, stop):
        configurations[1] = singletons[:previous_count + rule - start]
        for size in reversed(range(1, min(last_size, rule + 1))):
            updates = upd_array_filt_GPU(
                rule, configurations[size], definitions, assignments, block_size
            )
            if not updates.numel():
                continue
            if size + 1 == last_size:
                yield updates
            else:
                configurations[size + 1] = torch.cat((configurations[size + 1], updates))

    configurations[1] = singletons


def _grow_configurations(configurations, start, stop, definitions, assignments, block_size, *, omitted=None):
    """Yield completed configurations and retain the prefixes needed by later stages."""
    if start >= stop:
        return
    if omitted is not None:
        # Later stages have not populated their rows yet.
        omitted = omitted[:stop]
    indices = definitions if omitted is None else omitted
    splits = len(configurations) - 1
    cuda_batch = (
        splits >= 2 and len(configurations[1]) == start and block_size > 0
        and assignments.is_cuda and indices.device == assignments.device
    )
    if cuda_batch and splits == 2:
        yield from _grow_pairs(
            configurations, start, stop, definitions, assignments, block_size, omitted=omitted,
        )
        return
    if (
        cuda_batch and 3 <= splits <= 12 and stop < 2**23
        and 1 <= indices.shape[1] <= 256
        and indices.dtype in (torch.int32, torch.int64)
        and assignments.dtype == torch.int8
        and indices.is_contiguous() and assignments.is_contiguous()
    ):
        kernels = load_kernels("._ancestry_kernels", __package__, assignments.device)
        if kernels is not None:
            yield from kernels.grow_configurations(
                configurations, start, stop, definitions, assignments, block_size, omitted=omitted,
            )
            return

    if splits >= 3:
        # A later stage may outgrow the CUDA relation table. The incremental
        # path appends CPU matrices, including any prefixes kept by the kernel.
        for size, configuration in enumerate(configurations):
            if configuration.is_cuda:
                configurations[size] = configuration.cpu()
    yield from _grow_incrementally(configurations, start, stop, definitions, assignments, block_size)


def _scoring_batches(chunks, splits, block_size):
    """Keep SODT block boundaries (including tie order) across generation tiles."""
    row_bytes = 4 * splits * (splits + 1)
    target = max(block_size, _CONFIG_BUFFER_BYTES // row_bytes)
    pending = []
    count = 0
    for rows in chunks:
        pending.append(rows)
        count += len(rows)
        if count >= target:
            batch = pending[0] if len(pending) == 1 else torch.cat(pending)
            count %= block_size
            full = len(batch) - count
            pending = [batch[full:]] if count else []
            yield batch[:full]
            del batch
    if pending:
        del rows
        batch = pending[0] if len(pending) == 1 else torch.cat(pending)
        pending.clear()
        yield batch
