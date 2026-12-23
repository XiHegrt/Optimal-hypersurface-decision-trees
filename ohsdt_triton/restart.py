"""Run HODT with a fresh candidate pool per search and a total time budget."""

import sys
from math import inf
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

if __package__:
    from ._triton import check_triton
    from .hodt import HODT, _prefix_length
    from .run_hodt import load_dataset
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ohsdt_triton._triton import check_triton
    from ohsdt_triton.hodt import HODT, _prefix_length
    from ohsdt_triton.run_hodt import load_dataset


def HODT_restart(
    X, y, K, max_depth, N_min, *, candidate_prefix=None, total_time_limit, poly_degree=1,
    block_size_ncs=None, block_size_sodt_vec=None,
    seed=2024, device="cuda", verbose=True, cache_rule_weights=False,
):
    """Return the best tree, its objective, and the run history.

    Each search draws a new permutation and scores on the full X and y.
    A full candidate pool needs only one search. CUDA OOM ends the experiment.
    cache_rule_weights enables HODT's per-search weight cache for each run.
    """
    check_triton(device)
    rng = np.random.default_rng(seed)
    candidate_prefix = _prefix_length(candidate_prefix, len(X))
    best_tree, best_cost = None, inf
    counts = y.unique(return_counts=True)[1]
    lower_bound = len(y) - int(counts.sort(descending=True).values[:K + 1].sum())
    history = []
    start = perf_counter()

    while perf_counter() - start < total_time_limit:
        inds = rng.permutation(len(X)).tolist()
        torch.cuda.reset_peak_memory_stats(device)
        run_start = perf_counter()
        status = "completed"

        try:
            tree, cost = HODT(
                inds, X, y, K, max_depth, N_min, poly_degree=poly_degree,
                candidate_prefix=candidate_prefix, block_size_ncs=block_size_ncs,
                block_size_sodt_vec=block_size_sodt_vec, device=device,
                cache_rule_weights=cache_rule_weights, try_direct=not history,
                verbose=verbose, time_limit=total_time_limit - (run_start - start),
            )[:2]
            torch.cuda.synchronize(device)
            if perf_counter() - start >= total_time_limit:
                status = "time_limit"
        except torch.cuda.OutOfMemoryError:
            tree, cost = None, inf
            status = "oom"

        if tree is not None:
            cost = int(cost)
            if cost < best_cost:
                best_tree, best_cost = tree, cost

        record = {
            "run": len(history) + 1,
            "candidate_prefix": candidate_prefix,
            "seconds": perf_counter() - run_start,
            "objective": cost if tree is not None else None,
            "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
            "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 1024**3,
            "status": status,
        }
        history.append(record)
        print(record)
        del tree

        if status != "completed" or best_cost == lower_bound or candidate_prefix == len(X) or cost == inf:
            break

    return best_tree, best_cost, history


if __name__ == "__main__":
    dataset_path = None
    device = "cuda"
    K = 2
    max_depth = 3
    N_min = None
    poly_degree = 1
    candidate_prefix = 20
    total_time_limit = 30 * 60
    seed = 2024
    verbose = False

    if dataset_path is None:
        X = torch.tensor(
            [[-0.8, -0.3], [-0.5, 0.4], [-0.2, -0.9], [0.2, 0.8], [0.6, -0.4], [0.9, 0.6]],
            dtype=torch.float64, device=device,
        )
        y = torch.tensor([0, 0, 1, 1, 0, 1], device=device)
    else:
        X, y = load_dataset(dataset_path, device)

    start = perf_counter()
    tree, objective, history = HODT_restart(
        X, y, K, max_depth, N_min, candidate_prefix=candidate_prefix,
        total_time_limit=total_time_limit, poly_degree=poly_degree,
        seed=seed, device=device, verbose=verbose,
    )
    print(f"Runs: {len(history)}")
    print(f"Time taken: {perf_counter() - start:.3f} seconds")
    print(f"Best objective: {objective}")
    if tree is not None:
        tree.print_tree()
