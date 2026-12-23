"""Search disjoint and overlapping class partitions with affine separators."""

from functools import lru_cache
from itertools import combinations
from time import perf_counter
from typing import NamedTuple, Union

import torch


class Split(NamedTuple):
    """An unscaled normal, constrained row indices and two subtrees (or labels)."""
    normal: torch.Tensor
    negative: torch.Tensor
    positive: torch.Tensor
    low: Union[int, "Split"]
    high: Union[int, "Split"]


def score_space(X):
    """U spans attainable scores. The second matrix maps coordinates to normals."""
    augmented = torch.cat((X, X.new_ones(len(X), 1)), dim=1)
    U, s, Vh = torch.linalg.svd(augmented, full_matrices=False,
                              driver="gesvd" if X.is_cuda else None)
    rank = int((s > s[0] * 2e-13).sum())
    return U[:, :rank].contiguous(), (Vh[:rank, :-1].T / s[:rank]).contiguous()


def margin_lp(signed, deadline):
    """Find coordinates with signed score >= 1. A failed solve is inconclusive."""
    if perf_counter() >= deadline:
        return None
    try:
        from scipy.optimize import linprog
    except ImportError:
        return None
    if not signed.isfinite().all():
        return None
    n, d = signed.shape
    constraints = -signed.cpu().numpy()
    remaining = deadline - perf_counter()
    if remaining <= 0:
        return None
    result = linprog([0.] * d, constraints, [-1.] * n, bounds=(None, None),
                     method="highs-ipm", options={"time_limit": min(0.35, remaining)})
    return signed.new_tensor(result.x) if result.success else None


def _separator(X, negative, positive, deadline):
    signed, normals = score_space(X[torch.cat((negative, positive))])
    signed[:len(negative)].neg_()
    # Douglas-Rachford between the space of signed scores and the positive orthant.
    q = signed.new_ones(len(signed))
    for step in range(3000):
        coordinates = signed.T @ q
        scores = signed @ coordinates
        if step % 50 == 0:
            if scores.min() > 0.01:
                return normals @ coordinates
            if perf_counter() >= deadline:
                return None
        q += (2 * scores - q).clamp_min(1) - scores
    coordinates = margin_lp(signed, deadline)
    return None if coordinates is None else normals @ coordinates


def _partitions(classes, budget):
    """Each shared label costs one extra leaf. Break reflection symmetry."""
    m = len(classes)
    for count in range(min(m - 2, budget + 1 - m) + 1):
        for shared in combinations(classes, count):
            exclusive = tuple(c for c in classes if c not in shared)
            for size in range(len(exclusive) // 2, 0, -1):
                for low in combinations(exclusive, size):
                    if 2 * size == len(exclusive) and exclusive[0] not in low:
                        continue
                    high = tuple(c for c in exclusive if c not in low)
                    yield low, high, shared


def class_trees(X, y, labels, counts, K, max_depth, deadline):
    """Generate candidates, including alternative choices at a tied cutoff."""
    @lru_cache(maxsize=128)
    def indices(classes):
        return torch.where(torch.isin(y, y.new_tensor(classes)))[0]

    @lru_cache(maxsize=128)
    def separator(a, b):
        return _separator(X, indices(a), indices(b), deadline)

    def search(classes, budget, depth):
        if perf_counter() >= deadline:
            return
        if len(classes) == 1:
            if budget == 0:
                yield classes[0]
            return
        if depth > max_depth or budget < len(classes) - 1:
            return
        for a, b, shared in _partitions(classes, budget):
            if perf_counter() >= deadline:
                return
            low, high = tuple(sorted(a + shared)), tuple(sorted(b + shared))
            if (max(len(low), len(high)) - 1).bit_length() > max_depth - depth:
                continue
            w = separator(a, b) if a < b else separator(b, a)
            if w is None:
                continue
            for left_budget in range(len(low) - 1, budget - len(high) + 1):
                if perf_counter() >= deadline:
                    return
                for left in search(low, left_budget, depth + 1):
                    for right in search(high, budget - 1 - left_budget, depth + 1):
                        yield Split(w if a < b else -w, indices(a), indices(b), left, right)

    r = min(len(labels), K + 1)
    cutoff = counts[r - 1]
    fixed = [c for c, n in zip(labels, counts) if n > cutoff]
    tied = [c for c, n in zip(labels, counts) if n == cutoff]
    for choice in combinations(tied, r - len(fixed)):
        if perf_counter() >= deadline:
            return
        # Each child loses at least one label. No path needs more than r-1 tests.
        classes = tuple(sorted(fixed + list(choice)))
        for used in range(r - 1, min(K + 1, 1 << (r - 1))):
            yield from search(classes, used, 0)
