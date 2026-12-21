import torch


def _ancestry(assignments):
    sums = assignments.sum(dim=-1)
    one_side = sums.abs() >= (assignments != 0).sum(dim=-1)
    return sums.sign(), one_side.all(dim=-1)


def upd_ar_with_filt_GPU(nc_arMats, a, cs, hyper_asgns):
    """Compute the new ancestry row and column and the legacy pruning mask."""
    combinations = nc_arMats[:, 0, :].long().to(cs.device)
    row, new_rule_is_ancestor = _ancestry(hyper_asgns[a][cs[combinations]])
    col, old_rules_are_ancestors = _ancestry(hyper_asgns[combinations][..., cs[a]])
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
    updated = torch.zeros((size, K + 2, K + 1), dtype=torch.int32)
    block_size = size if hyper_asgns.device.type == "cpu" else int(block_size_ncs)
    start = 0
    for block in ncs.split(block_size):
        count, keep, column, row = upd_ar_with_filt_GPU(block, a, cs, hyper_asgns)
        if not count:
            continue
        stop = start + count
        extension = updated[start:stop]
        extension[:, :-1, :-1] = block[keep]
        extension[:, 0, -1] = a
        extension[:, 1:-1, -1] = column[keep]
        extension[:, -1, :-1] = row[keep]
        start = stop
    return updated[:start]


def _grow_configurations(configurations, start, stop, definitions, assignments, block_size):
    for rule in range(start, stop):
        for size in reversed(range(1, min(len(configurations) - 1, rule + 1))):
            updates = upd_array_filt_GPU(
                rule, configurations[size], definitions, assignments, block_size
            )
            if updates.shape[0]:
                configurations[size + 1] = torch.cat((configurations[size + 1], updates))

        singleton = torch.tensor([[[rule], [0]]], dtype=torch.int32)
        configurations[1] = torch.cat((configurations[1], singleton))
