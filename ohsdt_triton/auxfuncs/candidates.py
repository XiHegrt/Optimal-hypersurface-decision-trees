from math import comb

import torch

from .features import fit_w


_FIT_WORKSPACE_BYTES = 128 * 1024**2


def _complement_definitions(omitted, indices, dimension):
    present = ~(omitted.unsqueeze(-1) == indices).any(dim=1)
    return indices.expand(omitted.shape[0], -1)[present].reshape(-1, dimension)


def _unrank_into(rows, first, indices, limits):
    """Vectorize unranking() over consecutive ranks in the original order."""
    ranks = torch.arange(first, first + len(rows), device=rows.device)
    for size in range(rows.shape[1], 1, -1):
        # C(x-1, size) <= rank < C(x, size). The last index is x-1,
        # and the prefix runs backwards within this block.
        ends = limits[size - 2]
        offsets = torch.searchsorted(ends, ranks, right=True)
        rows[:, size - 1] = indices[offsets + size - 1]
        ranks = ends[offsets] - ranks - 1
    rows[:, 0] = indices[ranks]


def _rule_batches(inds, dimension, combination_size, device, *, omitted=None):
    """Enumerate rules, optionally saving each rule's omitted sample indices."""
    stages = len(inds)
    size = combination_size
    use_complements = size != dimension
    indices = torch.as_tensor(inds, dtype=torch.long, device=device)
    definitions = indices.new_empty((comb(stages, size), dimension))
    if omitted is not None and (
        not use_complements or size not in (1, 2) or omitted.shape != (len(definitions), size)
        or omitted.device != indices.device or omitted.dtype != indices.dtype
        or not omitted.is_contiguous()
    ):
        raise ValueError("Expected a contiguous omitted index table for one or two omissions.")
    # Only binomial counts are needed to recover prefixes. For a prefix
    # of length i, at most stages - size sample positions can be skipped.
    limits = indices.new_tensor([
        [comb(i + skip, i) for skip in range(stages - size + 1)]
        for i in range(2, size + 1)
    ])
    chunk = 65536
    if use_complements:
        # Bound the temporary [rows, size, len(inds)] comparison mask.
        chunk = min(chunk, max(1, (8 << 20) // (size * len(inds))))

    for stage in range(stages):
        start, stop = comb(stage, size), comb(stage + 1, size)
        for first in range(start, stop, chunk):
            last = min(first + chunk, stop)
            rows = definitions[first:last]
            if use_complements:
                excluded = omitted[first:last] if omitted is not None else indices.new_empty((len(rows), size))
                _unrank_into(excluded, first, indices, limits)
                rows.copy_(_complement_definitions(excluded, indices, dimension))
            else:
                _unrank_into(rows, first, indices, limits)
        yield start, stop, definitions if use_complements else definitions[:stop]


def gen_models_GPU(hyper_asgns, pos_hyper_asgns, neg_hyper_asgns, cs, n1, X_device,
                   *, rule_weights=None):
    """Fit rules in bounded batches and write assignments in rule order."""
    samples, dimension = X_device.shape
    # Estimate the larger of the solve (points, LU, RHS, weights) and scoring
    # (weights, scores) workspaces. Library-specific scratch space is extra.
    elements = max(2 * dimension * (dimension + 1), dimension + samples)
    batch_size = max(1, _FIT_WORKSPACE_BYTES // (elements * X_device.element_size()))
    for first in range(0, len(cs), batch_size):
        definitions = cs[first:first + batch_size]
        rows = slice(n1 + first, n1 + first + len(definitions))
        weights = fit_w(X_device, definitions)
        scores = weights @ X_device.T
        if rule_weights is not None:
            rule_weights[rows].copy_(weights.detach())
        del weights
        scores.sub_(1).sign_()
        # Defining samples lie on the split, up to numerical rounding.
        scores.scatter_(1, definitions, 0)
        hyper_asgns[rows] = scores
        torch.eq(scores, 1, out=pos_hyper_asgns[rows])
        torch.eq(scores, -1, out=neg_hyper_asgns[rows])
        del scores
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
