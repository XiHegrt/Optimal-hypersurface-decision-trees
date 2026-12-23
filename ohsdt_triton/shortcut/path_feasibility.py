"""Bounded search for trees with several valid paths for the same label."""

from itertools import islice, permutations
from time import perf_counter

import torch

from .class_separability import Split, margin_lp, score_space


def _balanced(leaves):
    if len(leaves) == 1:
        return leaves[0]
    mid = len(leaves) // 2
    return _balanced(leaves[:mid]), _balanced(leaves[mid:])


def _shapes(labels, k):
    # Children are ordered negative, positive. Reflections give equivalent tests.
    if k > 3:
        # Sample larger topologies without enumerating all labelled trees.
        for order in islice(permutations(labels), 12):
            leaves = tuple(order[i % len(order)] for i in range(k + 1))
            yield _balanced(leaves)
            chain = leaves[-1]
            for label in reversed(leaves[:-1]):
                chain = (label, chain)
            yield chain
    elif len(labels) == 2:
        for a, b in permutations(labels):
            if k == 2:
                yield (a, (a, b))
            elif k == 3:
                yield (a, (a, (a, b)))
                yield (a, (b, (a, b)))
                yield ((a, b), (a, b))
    elif len(labels) == 3 and k == 3:
        for a, b, c in permutations(labels):
            yield ((a, b), (a, c))
            yield (a, (b, (a, c)))
            yield (a, (a, (b, c)))
            yield (b, (a, (a, c)))


def _paths(shape):
    """One preorder sign vector per leaf, zero at off-path tests."""
    if isinstance(shape, int):
        return [(shape, [])]
    low, high = map(_paths, shape)
    return ([(c, [-1] + p + [0] * (len(high) - 1)) for c, p in low] +
            [(c, [1] + [0] * (len(low) - 1) + p) for c, p in high])


def _candidate(shape, routes, normals):
    tests = iter(zip(routes.T, normals.T))

    def build(branch):
        if isinstance(branch, int):
            return branch
        signs, w = next(tests)
        low, high = torch.where(signs < 0)[0], torch.where(signs > 0)[0]
        left = build(branch[0])
        right = build(branch[1])
        if not len(low):
            return right
        return left if not len(high) else Split(w, low, high, left, right)

    return build(shape)


def _refit(U, routes, deadline):
    """Once a leaf is chosen for each sample, the split LPs are independent."""
    columns = []
    for signs in routes.T:
        used = signs != 0
        if not used.any():
            return None
        v = margin_lp(U[used] * signs[used, None], deadline)
        if v is None:
            return None
        columns.append(v)
    return torch.stack(columns, dim=1)


def _search(y, shapes, U, normals, deadline):
    paths = [_paths(t) for t in shapes]
    k = len(paths[0][0][1])
    labels = y.new_tensor([[c for c, _ in p] for p in paths])
    invalid = y[:, None, None, None] != labels[None, :, None, :]
    A = U.float()
    signs = A.new_tensor([[p for _, p in group] for group in paths])[None, :, None]
    # State axes: samples, shapes, independent starts, internal nodes.
    starts = min(128 // len(shapes), 2_000_000 // (len(y) * len(shapes) * k * (k + 1)))
    if starts < 1:
        return
    rng = torch.Generator(device=y.device).manual_seed(2024)
    state = torch.randn((len(y), len(shapes), starts, k), device=y.device,
                        dtype=A.dtype, generator=rng) * 3
    relaxation = torch.linspace(.55, 1.45, starts, device=y.device, dtype=A.dtype)[None, None, :, None]
    tried = set()
    for step in range(2400):
        coordinates = A.T @ state.flatten(1)
        scores = (A @ coordinates).view_as(state)
        if step % 25 == 0:
            if perf_counter() >= deadline:
                return
            # Try exact hits first. Periodically refit promising path assignments
            # with a unit-margin LP per split, even if a few signs are still wrong.
            loss = (.01 - scores.unsqueeze(-2) * signs).relu() * signs
            costs, choices = loss.square().sum(-1).masked_fill_(invalid, torch.inf).min(-1)
            refit = step % 100 == 0 and U.numel() <= 30_000
            penalties = costs.sum(0).flatten()
            best = penalties.argsort()[:12 if refit else 1]
            for index in best.tolist():
                h, j = divmod(index, starts)
                if perf_counter() >= deadline:
                    return
                routes = signs[0, h, 0, choices[:, h, j]]
                if penalties[index] == 0:
                    coeff = coordinates[:, index * k:(index + 1) * k].double()
                elif refit and len(tried) < 100:
                    key = routes.to(torch.int8).cpu().numpy().tobytes()
                    if key in tried:
                        continue
                    tried.add(key)
                    coeff = _refit(U, routes, deadline)
                else:
                    continue
                if coeff is not None:
                    yield _candidate(shapes[h], routes, normals @ coeff)

        reflected = 2 * scores - state
        delta = (1 - reflected.unsqueeze(-2) * signs).relu() * signs
        nearest = delta.square().sum(-1).masked_fill_(invalid, torch.inf).argmin(-1)
        correction = delta.gather(-2, nearest[..., None, None].expand(-1, -1, -1, 1, k))
        state.add_(relaxation * (scores - state + correction.squeeze(-2)))


def path_trees(X, y, labels, K, max_depth, deadline):
    """Try increasing split counts under a shared time and workspace budget."""
    if len(labels) > K or perf_counter() >= deadline:
        return
    U, normals = score_space(X)
    for k in range(len(labels), K + 1):
        if perf_counter() >= deadline or len(y) * k * (k + 1) > 2_000_000:
            return
        shapes = list(dict.fromkeys(_shapes(labels, k)))
        shapes = [t for t in shapes if all(sum(map(abs, p)) <= max_depth + 1 for _, p in _paths(t))]
        if shapes and perf_counter() < deadline:
            end = min(deadline, perf_counter() + 2.5) if k < K else deadline
            yield from _search(y, shapes, U, normals, end)
