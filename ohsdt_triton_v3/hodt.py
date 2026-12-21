from math import comb, inf
from time import perf_counter

import torch

from .auxfuncs.ancestry import _grow_configurations, _scoring_batches
from .auxfuncs.candidates import _rule_batches, gen_models_GPU
from .auxfuncs.features import embedding
from .auxfuncs.tree import Tree, decode_tree
from .sodt.search import map_sodt


def _timed_batches(chunks, splits, block_size, deadline):
    def before_deadline():
        for rows in chunks:
            if perf_counter() >= deadline:
                break
            yield rows

    for batch in _scoring_batches(before_deadline(), splits, block_size):
        # Preserve the fused pair search and the existing SODT tie boundaries.
        blocks = batch.split(block_size) if splits > 2 and len(batch) > block_size else (batch,)
        for block in blocks:
            if perf_counter() >= deadline:
                return
            yield block
            if perf_counter() >= deadline:
                return


def HODT(
    inds, X, y, K, max_depth, N_min, poly_degree=1, earlystop=None,
    block_size_ncs=200_000, block_size_sodt_vec=(30_000, 8_192, 64_000, 32_000, 100, 50),
    device="cuda", verbose=True, *, time_limit=None, timings=None,
):
    """Search for a tree with K splits over the ordered sample indices inds.

    X contains the features and y contains non-negative integer labels.
    Split realization assumes general position in the embedded feature space.
    max_depth bounds internal-node depth (root at zero). When set, N_min
    requires strictly more than N_min assigned training samples in each leaf.
    earlystop limits how many stages of candidate generation are evaluated.
    time_limit is a soft budget in seconds. Finish the current unit of work
    and decode the best completed candidate, if any, on expiration.
    """
    deadline = None if time_limit is None else perf_counter() + time_limit
    X_embed = embedding(X, poly_degree)
    sample_count, dimension = X_embed.shape
    index_count = len(inds)
    if index_count <= dimension:
        return None, inf, inds
    if N_min is not None and sample_count < (K + 1) * (N_min + 1):
        return None, sample_count
    if deadline is not None and perf_counter() >= deadline:
        return None, sample_count

    stages = index_count if earlystop is None else min(index_count, earlystop)
    combination_size = min(dimension, index_count - dimension)
    use_complements = combination_size != dimension
    rule_count = comb(stages, combination_size)
    block_index = K - 2 if use_complements else K - 1
    block_size_sodt = block_size_sodt_vec[block_index]
    max_depth = K if max_depth is None else max_depth
    max_label = y.max().item()
    X_device, y_device = X_embed.to(device), y.to(device)

    assignments = torch.empty((rule_count, sample_count), dtype=torch.int8, device=device)
    positive = torch.empty_like(assignments)
    negative = torch.empty_like(assignments)
    configurations = [torch.empty((0, size + 1, size), dtype=torch.int32) for size in range(K + 1)]
    best_candidate, best_cost, best_label = None, sample_count, None
    evaluated = 0
    best_error = sample_count + 1

    batches = _rule_batches(inds, stages, dimension, combination_size, device)
    for stage, (start, stop, definitions) in enumerate(batches):
        if deadline is not None and perf_counter() >= deadline:
            break
        if verbose:
            print(f"This is stage {stage}")
        stage_start = perf_counter()
        if timings is not None and device.startswith("cuda"):
            torch.cuda.synchronize()
            stage_start = perf_counter()
        if start == stop:
            continue
        gen_models_GPU(assignments, positive, negative, definitions[start:stop], start, X_device)
        chunks = _grow_configurations(
            configurations, start, stop, definitions, assignments, int(block_size_ncs),
        )
        stage_count = 0
        if deadline is None:
            batches_to_score = _scoring_batches(chunks, K, block_size_sodt)
        else:
            batches_to_score = _timed_batches(chunks, K, block_size_sodt, deadline)
        for batch in batches_to_score:
            stage_count += len(batch)
            tree, cost, label = map_sodt(
                batch, positive, negative, y_device, max_depth, N_min, max_label,
                block_size_sodt,
                incumbent=best_error if N_min is None and 2 <= max_label <= 9 else None,
            )
            del batch
            if tree is not None:
                error = int(cost)
                if error < best_error:
                    best_error = error
                    best_candidate, best_cost, best_label = tree, cost, label
                    if error == 0:
                        break
        del chunks, batches_to_score
        evaluated += stage_count
        if timings is not None:
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            timings.append({"stage": stage, "seconds": perf_counter() - stage_start,
                            "candidate_count": stage_count, "evaluated_total": evaluated})
        if verbose:
            print(f"Evaluated {stage_count} nested-combs in stage {stage} ({evaluated} total)")
        if best_error == 0 or (deadline is not None and perf_counter() >= deadline):
            break

    if best_candidate is None:
        return None, best_cost

    rules = best_candidate[best_candidate >= 0].long()
    values = decode_tree(
        X_device, best_candidate, y_device, definitions[rules], positive[rules], negative[rules],
        leaf_labels=(best_label // ((max_label + 1) ** torch.arange(K, -1, -1, device=y_device.device))) % (max_label + 1), N_min=N_min,
    )
    best_tree = Tree.array_to_tree(values)
    if best_error == 0 or verbose:
        print("Best configuration found:")
        best_tree.print_tree()
        print(f"with objective {best_cost}")
    return best_tree, best_cost
