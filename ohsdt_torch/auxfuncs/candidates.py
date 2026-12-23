from itertools import islice
from math import comb

import torch

from .features import fit_w


def right_upd_revol(a, M, cs):
    """Append a to the reversed (shorter) combinations to get the next block."""
    return torch.cat((cs.flip(0), cs.new_full((M, 1), a)), dim=1)


def split_asgns(asgns: torch.Tensor):
    return (asgns == 1).to(torch.int8).squeeze(1), (asgns == -1).to(torch.int8).squeeze(1)


def _grow_data_combinations(combinations, sample, stage):
    for size in reversed(range(min(len(combinations) - 1, stage + 1))):
        new_rows = right_upd_revol(sample, comb(stage, size), combinations[size])
        combinations[size + 1] = torch.cat((combinations[size + 1], new_rows))


def _complement_definitions(omitted, indices, dimension):
    present = ~(omitted.unsqueeze(-1) == indices).any(dim=1)
    return indices.expand(omitted.shape[0], -1)[present].reshape(-1, dimension)


def _rule_batches(inds, stages, dimension, combination_size, device):
    combinations = [torch.empty((1, 0), dtype=torch.long, device=device)]
    combinations.extend(
        torch.empty((0, size), dtype=torch.long, device=device)
        for size in range(1, combination_size + 1)
    )
    use_complements = combination_size != dimension
    if use_complements:
        indices = torch.as_tensor(inds, dtype=torch.long, device=device)
        definitions = torch.empty((comb(stages, combination_size), dimension), dtype=torch.long, device=device)

    for stage, sample in enumerate(islice(inds, stages)):
        _grow_data_combinations(combinations, sample, stage)
        start, stop = comb(stage, combination_size), comb(stage + 1, combination_size)
        if use_complements:
            if start != stop:
                definitions[start:stop] = _complement_definitions(
                    combinations[-1][start:stop], indices, dimension
                )
        else:
            definitions = combinations[-1]
        yield start, stop, definitions


def gen_models_GPU(hyper_asgns, pos_hyper_asgns, neg_hyper_asgns, cs, n1, X_device):
    """Fit the rules defined by cs and store their training-set assignments."""
    weights = fit_w(X_device, cs)
    assignments = torch.sign(weights @ X_device.T - 1)
    # The defining samples lie on the split, up to numerical rounding.
    assignments.scatter_(1, cs, 0)
    positive, negative = split_asgns(assignments)
    rows = slice(n1, n1 + cs.shape[0])
    hyper_asgns[rows] = assignments
    pos_hyper_asgns[rows] = positive
    neg_hyper_asgns[rows] = negative
    return hyper_asgns, pos_hyper_asgns, neg_hyper_asgns


def unranking(r, N, K, inds):
    """Recover the defining indices of a rule from its direct-enumeration rank."""
    if K == 0:
        return []
    r = int(r)
    x = K
    while comb(x, K) <= r:
        x += 1
    return unranking(comb(x, K) - r - 1, N, K - 1, inds) + [inds[x - 1]]


def asgns_gen(K):
    assignments = [[]]
    for _ in range(K):
        assignments = [row + [1] for row in assignments] + [row + [-1] for row in assignments]
    return assignments
