"""Try increasingly general constructions before enumerating candidate rules."""

from operator import index
from time import perf_counter

import torch

from ..auxfuncs.tree import Tree
from .class_separability import Split, class_trees
from .path_feasibility import path_trees


def _direction(rows, constraints, slab=False):
    """Project onto the null space without forming a d-by-d matrix."""
    vectors = rows - (rows @ torch.linalg.pinv(constraints)) @ constraints
    w = vectors[vectors.norm(dim=1).argmax()]
    # Move a zero off the slab plane while retaining at least half each nonzero gap.
    for _ in range(len(rows) if slab else 0):
        gaps = (rows @ w).abs()
        v = vectors[gaps.argmin()]
        if gaps.min() > 0 or not (change := (rows @ v).abs().max()):
            break
        w = w + v * (gaps.masked_fill(gaps == 0, torch.inf).min() / (2 * change))
    return w


def _project(X, y, parts):
    if len(parts) == 1:
        return int(y[parts[0][0]])
    reps = X[torch.stack([g[0] for g in parts])]
    diffs = torch.cat([X[g[1:]] - X[g[0]] for g in parts])
    w = _direction(reps - reps[0], diffs)
    scores, indices = (reps @ w).sort()
    mid = len(parts) // 2
    cut = mid
    if scores[mid - 1] == scores[mid] and scores[0] < scores[-1]:
        cut = int(scores.diff().argmax()) + 1
    ordered = [parts[i] for i in indices.tolist()]
    low, high = ordered[:cut], ordered[cut:]
    return Split(w, torch.cat(low), torch.cat(high), _project(X, y, low), _project(X, y, high))


def _algebraic(X, y, labels, counts, K):
    d = X.shape[1]
    projection = d >= sum(counts[:K + 1]) - K
    slab = K >= len(labels) and d >= len(y) - counts[0]
    if not (projection or slab):
        return
    groups = [torch.where(y == label)[0] for label in labels[:K + 1]]
    if projection:
        parts = groups.copy()
        while len(parts) <= K:
            parts.sort(key=len)
            parts.extend(parts.pop().chunk(2))
        yield _project(X, y, parts)
    if slab:
        main, rest = groups[0], torch.cat(groups[1:])
        offsets = X[main] - X[rest[0]]
        w = _direction(offsets, X[rest[1:]] - X[rest[0]], slab=True)
        plan = _project(X, y, groups[1:])
        for normal in (w, -w):
            side = main[offsets @ normal > 0]
            if len(side):
                plan = Split(normal, rest, side, plan, labels[0])
        yield plan


def _cut(X, rows, normal, negative, positive, quota):
    """Choose a nonzero threshold inside the open gap for Tree's unit test."""
    a, b = X[negative], X[positive]
    for direction in (normal, b.mean(0) - a.mean(0)):
        lower, upper = float((a @ direction).max()), float((b @ direction).min())
        if len(rows) > len(a) + len(b):
            # Shared or omitted classes may lie exactly at the midpoint.
            values = (X[rows] @ direction).sort().values
            if quota:
                lower = max(lower, float(values[quota - 1]))
                upper = min(upper, float(values[-quota]))
            inside = values[(values > lower) & (values < upper)]
            if len(inside):
                edges = torch.cat((X.new_tensor([lower]), inside, X.new_tensor([upper])))
                j = int(edges.diff().argmax())
                lower, upper = edges[j:j + 2].tolist()
        t = lower / 2 + upper / 2 or lower / 2
        if lower < t < upper and t:
            return direction / t, t > 0
    return None


def _padding_cut(X, rows, quota, root):
    if len(rows) >= 2:
        w = X[rows[-1]] - X[rows[0]]
        a, b = rows[(X[rows] @ w).argsort()].chunk(2)
        cut = _cut(X, rows, w, a, b, quota)
        if cut is not None:
            return cut[0]
    # Without a quota a repeated root test also preserves strict signs.
    return None if quota else root.value


def _verified_tree(plan, X, y, K, max_depth, quota, target):
    """Realize a fresh tree, pad shallow leaves and replay every arriving row."""
    plans = [plan]
    for branch in plans:
        if isinstance(branch, Split):
            plans.extend((branch.low, branch.high))
    extra = K - len(plans) // 2
    if extra < 0 or isinstance(plan, int):
        return None
    root = Tree(None)
    queue = [(root, plan, torch.arange(len(y), device=X.device), 0)]
    error = 0
    for node, branch, rows, depth in queue:
        if len(rows) < quota:
            return None
        if isinstance(branch, int):
            if not extra or len(rows) < 2 * quota or depth > max_depth:
                node.value = branch
                error += int((y[rows] != branch).sum())
                continue
            node.value = _padding_cut(X, rows, quota, root)
            if node.value is None:
                return None
            extra -= 1
            left = right = branch
        else:
            if depth > max_depth or len(rows) < 2 * quota:
                return None
            cut = _cut(X, rows, branch.normal, branch.negative, branch.positive, quota)
            if cut is None:
                return None
            node.value, positive = cut
            left, right = (branch.high, branch.low) if positive else (branch.low, branch.high)
        if not node.value.isfinite().all() or not node.value.any():
            return None
        scores = torch.stack([torch.dot(node.value, p) for p in X[rows]]) - 1 if len(rows) else X.new_empty(0)
        if not scores.isfinite().all() or (scores == 0).any():
            return None
        node.left, node.right = Tree(None), Tree(None)
        queue.append((node.left, left, rows[scores > 0], depth + 1))
        queue.append((node.right, right, rows[scores < 0], depth + 1))
    if len(queue) == 2 * K + 1 and error == target:
        return root, error


@torch.no_grad()
def direct_construction(X, y, K, max_depth, N_min, *, deadline=None):
    """Return a verified tree at the leaf-count bound or None to resume enumeration."""
    n, K = len(X), index(K)
    quota = 0 if N_min is None else max(0, N_min + 1)
    max_depth = K if max_depth is None else max_depth
    if deadline is not None and perf_counter() >= deadline:
        return None
    if not 1 <= K < n or n < (K + 1) * quota or K.bit_length() > max_depth + 1:
        return None
    labels, counts = y.unique(return_counts=True)
    if len(labels) < 2 or not X.isfinite().all() or (X == X[0]).all():
        return None
    counts, order = counts.sort(descending=True, stable=True)
    labels, counts = labels[order].tolist(), counts.tolist()
    target = n - sum(counts[:K + 1])
    X = X.double()
    stop = float("inf") if deadline is None else deadline

    def stage_deadline():
        now = perf_counter()
        # Reserve time for the enumeration fallback on timed searches.
        return now + min(5., (stop - now) / 3)

    stages = (
        lambda: _algebraic(X, y, labels, counts, K),
        lambda: class_trees(X, y, labels, counts, K, max_depth, stage_deadline()),
        lambda: path_trees(X, y, labels, K, max_depth, stage_deadline()),
    )
    for candidates in stages:
        if perf_counter() >= stop:
            break
        try:
            for plan in candidates():
                result = _verified_tree(plan, X, y, K, max_depth, quota, target)
                if result is not None:
                    return result
        except torch.linalg.LinAlgError:
            continue
    return None
