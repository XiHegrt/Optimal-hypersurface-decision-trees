from math import comb, inf
from operator import index
from time import perf_counter

import torch

from ._triton import check_triton
from .blocks import resolve_blocks
from .auxfuncs.ancestry import _grow_configurations, _scoring_batches
from .auxfuncs.candidates import _rule_batches, gen_models_GPU
from .auxfuncs.features import embedding
from .auxfuncs.tree import Tree, decode_tree
from .sodt.search import map_sodt
from .shortcut.direct_construction import direct_construction


def _prefix_length(candidate_prefix, count):
    if candidate_prefix is None:
        return count
    length = index(candidate_prefix)
    if length < 0:
        raise ValueError("candidate_prefix must be non-negative")
    return min(length, count)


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
    inds, X, y, K, max_depth, N_min, poly_degree=1, candidate_prefix=None,
    block_size_ncs=None, block_size_sodt_vec=None,
    device="cuda", verbose=True, *, time_limit=None, timings=None, cache_rule_weights=False,
    try_direct=True,
):
    """Search for a tree with K splits over the ordered sample indices inds.

    X contains the features and y contains non-negative integer labels.
    Split realization assumes general position in the embedded feature space.
    max_depth bounds internal-node depth (root at zero). When set, N_min
    requires strictly more than N_min assigned training samples in each leaf.
    Direct construction uses all training rows. Set try_direct=False to run
    just the enumeration search. In the enumeration search,
    only inds[:candidate_prefix] may define splits (default: all inds).
    Omitted block sizes are chosen before enumeration using available GPU memory.
    Scoring, leaf constraints and tree reconstruction use every row of X and y.
    cache_rule_weights=False saves memory by refitting the winning rules in
    float64. True keeps the search weights for every rule on device, avoiding
    numerical differences from refitting. Both modes verify the returned tree.
    time_limit is a soft budget in seconds. Finish the current unit of work
    and decode the best completed candidate, if any, on expiration.
    """
    deadline = None if time_limit is None else perf_counter() + time_limit
    check_triton(device)
    X_embed = embedding(X, poly_degree)
    sample_count, dimension = X_embed.shape
    pool_size = _prefix_length(candidate_prefix, len(inds))
    max_depth = K if max_depth is None else max_depth
    if try_direct and (deadline is None or perf_counter() < deadline):
        direct_features = X_embed.to(device)
        if X.device != direct_features.device:
            direct_features = embedding(X.to(device), poly_degree)
        result = direct_construction(direct_features, y.to(device), K, max_depth, N_min, deadline=deadline)
        del direct_features
        if result is not None:
            if verbose:
                print(f"Direct construction found an optimal tree with objective {result[1]}")
            return result

    candidate_inds = inds[:pool_size]
    rule_count = comb(pool_size, dimension)
    if rule_count < K:
        return None, inf
    if N_min is not None and sample_count < (K + 1) * (N_min + 1):
        return None, sample_count
    if deadline is not None and perf_counter() >= deadline:
        return None, sample_count

    # When the entire pool defines one rule, enumerate it directly.
    omitted = pool_size - dimension
    use_complements = 0 < omitted < dimension
    combination_size = omitted if use_complements else dimension
    max_label = y.max().item()
    X_device, y_device = X_embed.to(device), y.to(device)
    block_size_ncs, block_size_sodt = resolve_blocks(
        X_device, max_label + 1, K, pool_size, max_depth, N_min, cache_rule_weights,
        block_size_ncs, block_size_sodt_vec,
    )
    if verbose:
        print(f"Rules={rule_count}, NCS block={block_size_ncs}, SODT block={block_size_sodt}")

    omitted_indices = None
    if K >= 2 and use_complements and omitted <= 2:
        omitted_indices = torch.empty((rule_count, omitted), dtype=torch.long, device=device)
    assignments = torch.empty((rule_count, sample_count), dtype=torch.int8, device=device)
    positive = torch.empty_like(assignments)
    negative = torch.empty_like(assignments)
    # A later configuration can use any earlier rule. Re-solving a smaller
    # batch at decode time can change signs for ill-conditioned definitions.
    rule_weights = X_device.new_empty((rule_count, dimension)) if cache_rule_weights else None
    configurations = [torch.empty((0, size + 1, size), dtype=torch.int32) for size in range(K + 1)]
    best_candidate, best_cost, best_label = None, sample_count, None
    evaluated = 0
    best_error = sample_count + 1

    batches = _rule_batches(candidate_inds, dimension, combination_size, device, omitted=omitted_indices)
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
        gen_models_GPU(assignments, positive, negative, definitions[start:stop], start, X_device,
                       rule_weights=rule_weights)
        chunks = _grow_configurations(
            configurations, start, stop, definitions, assignments, block_size_ncs,
            omitted=omitted_indices,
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
    weights = rule_weights[rules] if rule_weights is not None else None
    pos, neg = positive[rules], negative[rules]
    del rule_weights, assignments, positive, negative
    powers = (max_label + 1) ** torch.arange(K, -1, -1, device=y_device.device)
    values, assigned_leaves = decode_tree(
        X_device, best_candidate, y_device, definitions[rules], pos, neg,
        leaf_labels=(best_label // powers) % (max_label + 1), N_min=N_min,
        weights=weights, return_assignment=True,
    )
    best_tree = Tree.array_to_tree(values)
    features = (X_device.to(best_tree.value.dtype) if X.device == X_device.device
                else best_tree._features(X, poly_degree))
    best_tree._validate_training(features, y_device, assigned_leaves, pos, neg, best_error, N_min)
    if best_error == 0 or verbose:
        print("Best configuration found:")
        best_tree.print_tree()
        print(f"with objective {best_cost}")
    return best_tree, best_cost
