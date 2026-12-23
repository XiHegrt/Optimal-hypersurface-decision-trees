from math import comb, inf

import torch

from .auxfuncs.ancestry import _grow_configurations
from .auxfuncs.candidates import _rule_batches, gen_models_GPU
from .auxfuncs.features import embedding
from .auxfuncs.tree import Tree, decode_tree
from .sodt.scoring import make_leaf_labels
from .sodt.search import map_sodt


def HODT(
    inds, X, y, K, max_depth, N_min, poly_degree=1, earlystop=None,
    block_size_ncs=1e4, block_size_sodt_vec=(3000, 2000, 1000, 500, 100, 50),
    device="cuda", verbose=True,
):
    """Search for a tree with K splits over the ordered sample indices inds.

    X contains the features and y contains non-negative integer labels.
    Split realization assumes general position in the embedded feature space.
    max_depth bounds internal-node depth (root at zero). When set, N_min
    requires strictly more than N_min assigned training samples in each leaf.
    earlystop limits how many stages of candidate generation are evaluated.
    """
    X_embed = embedding(X, poly_degree)
    sample_count, dimension = X_embed.shape
    index_count = len(inds)
    if index_count <= dimension:
        return None, inf, inds
    if N_min is not None and sample_count < (K + 1) * (N_min + 1):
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
    leaf_labels = make_leaf_labels(max_label + 1, K + 1, y_device.device)

    assignments = torch.empty((rule_count, sample_count), dtype=torch.int8, device=device)
    positive = torch.empty_like(assignments)
    negative = torch.empty_like(assignments)
    configurations = [torch.empty((0, size + 1, size), dtype=torch.int32) for size in range(K + 1)]
    empty_batch = configurations[K]
    best_candidate, best_cost, best_label = None, sample_count, None
    evaluated = 0

    batches = _rule_batches(inds, stages, dimension, combination_size, device)
    for stage, (start, stop, definitions) in enumerate(batches):
        if verbose:
            print(f"This is stage {stage}")
        if start != stop:
            gen_models_GPU(assignments, positive, negative, definitions[start:stop], start, X_device)
            _grow_configurations(configurations, start, stop, definitions, assignments, int(block_size_ncs))

        batch = configurations[K]
        if batch.shape[0]:
            evaluated += batch.shape[0]
            if verbose:
                print(f"The number of nested-combs need to be evaluated in {stage}th stage is {batch.shape[0]}")
            tree, cost, label = map_sodt(
                batch, positive, negative, y_device, max_depth, N_min, max_label,
                block_size_sodt, leaf_labels,
            )
            if tree is not None and (best_candidate is None or cost < best_cost):
                best_candidate, best_cost, best_label = tree, cost, label
                if cost == 0:
                    break
            configurations[K] = empty_batch

        if verbose:
            print(f"The total number of nested-combs evaluated in {stage}th stage is {evaluated}")

    if best_candidate is None:
        return None, best_cost

    rules = best_candidate[best_candidate >= 0].long()
    values = decode_tree(
        X_device, best_candidate, y_device, definitions[rules], positive[rules], negative[rules],
        leaf_labels=leaf_labels[best_label], N_min=N_min,
    )
    best_tree = Tree.array_to_tree(values)
    if best_cost == 0 or verbose:
        print("The optimal configuration is:")
        best_tree.print_tree()
        print(f"with objective {best_cost}")
    return best_tree, best_cost
