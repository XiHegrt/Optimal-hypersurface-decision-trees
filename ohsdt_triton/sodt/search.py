"""Search the generated heap trees using the exact reachable-leaf error."""
import torch

from .._triton import load_kernels
from .expansion import _unique_trees, route_and_extend
from .general import fused_insertion_slots
from .scoring import mintree_batch


def _score_candidates(trees, combinations, counts, positive, negative, y, num_classes, n_min, labels,
                      incumbent=None):
    leaves = combinations.size(1) + 1
    supported = (
        labels is None and 2 <= leaves <= 10 and 1 <= num_classes <= (10 if n_min is None else 8)
        and num_classes ** leaves <= 1 << 20 and trees.size(-1) <= 8191
        and y.is_cuda and y.ndim == 1 and y.is_contiguous() and y.dtype == torch.int64
        and y.device == trees.device == positive.device == negative.device
        and positive.shape == negative.shape and positive.shape[1] == y.numel()
        and y.numel() < (1 << 31) - 1 and (n_min is None or isinstance(n_min, int))
    )
    reducer = load_kernels(".local_rows", __package__, trees.device) if supported else None
    if reducer is None:
        ordered = _unique_trees(trees, combinations, counts)
        return mintree_batch(ordered, positive, negative, y, n_min, num_classes - 1, labels)

    # Duplicated trees have identical costs. Comparing the heap on equal costs
    # preserves the sorted-unique winner without sorting the full candidate set.
    from . import constrained, direct, fused_hist

    rows, valid = reducer.materialize(trees, combinations, counts)
    scores, labels_by_block = [], []
    # Bound temporary rows for sample masks, histogram bins and label reductions.
    groups = (num_classes ** leaves + 255) // 256
    bins = 1 << ((num_classes << leaves) - 1).bit_length()
    bytes_per_tree = max(4 * y.numel(), 4 * bins + 8 * groups, 1)
    chunk = max(1, min(32768, (12 << 20) // bytes_per_tree))
    for start in range(0, len(rows), chunk):
        block = rows[start:start + chunk]
        if n_min is None:
            batch_costs, batch_labels = fused_hist.scorer(
                block, positive, negative, y, num_classes, leaves, incumbent=incumbent,
            )
        else:
            masks = direct.pack(block, positive, negative, leaves)
            batch_costs, batch_labels = constrained.score_masks(masks, y, num_classes, leaves, n_min)
        scores.append(batch_costs)
        labels_by_block.append(batch_labels)
    costs = scores[0] if len(scores) == 1 else torch.cat(scores)
    label_ids = labels_by_block[0] if len(labels_by_block) == 1 else torch.cat(labels_by_block)
    costs.masked_fill_(~valid, y.numel() + 1)
    best = reducer.winner(costs, rows)
    cost = costs.index_select(0, best)[0]
    if cost.item() > y.numel():
        return None, y.numel(), None
    return rows.index_select(0, best)[0], cost, label_ids.index_select(0, best)[0]


def batch_sodt_GPU(ncs_arMats, pos_hyper_asgns, neg_hyper_asgns, y, L,
                   Nmin=None, max_depth=None, device="cuda", leaf_labels=None, *, _binary_masks=False,
                   incumbent=None):
    matrices = ncs_arMats.to(device)
    batch, _, k = matrices.shape
    if not batch or (Nmin is not None and y.numel() < (k + 1) * (Nmin + 1)):
        return None, y.numel(), None
    depth = k if max_depth is None else max_depth
    if k == 2 and depth >= 1 and leaf_labels is None and Nmin is None:
        pair = load_kernels(".pair", __package__, matrices.device)
        if pair is not None and pair.pair_supported(matrices, pos_hyper_asgns, neg_hyper_asgns, y, L + 1):
            return pair.pair_search(matrices, pos_hyper_asgns, neg_hyper_asgns, y, L + 1,
                                    method="direct" if L + 1 <= 3 else "hist")

    combinations = matrices[:, 0].to(torch.int32)
    relations = matrices[:, 1:].to(torch.int8)
    candidates = torch.arange(k, device=matrices.device, dtype=torch.int32).expand(batch, 1, k)
    trees = combinations.new_full((batch, 1, 1), -1)
    counts = combinations.new_ones(batch)
    for level in range(k):
        heap_width = 2 ** (min(level, depth) + 2) - 1
        trees, candidates, counts = route_and_extend(
            trees, candidates, counts, relations, level, depth, heap_width, route=fused_insertion_slots,
        )
        if not trees.size(1):
            return None, y.numel(), None
    return _score_candidates(trees, combinations, counts, pos_hyper_asgns, neg_hyper_asgns,
                             y, L + 1, Nmin, leaf_labels, incumbent)


def map_sodt(ncs_arMats, pos_hyper_asgns, neg_hyper_asgns, y, max_depth, N_min, L,
             block_size_sodt, leaf_labels=None, *, _binary_masks=False, incumbent=None):
    if 0 < len(ncs_arMats) <= block_size_sodt:
        return batch_sodt_GPU(ncs_arMats, pos_hyper_asgns, neg_hyper_asgns, y, L, N_min,
                              max_depth, pos_hyper_asgns.device, leaf_labels, incumbent=incumbent)
    # Reduce the winners of several K=2 blocks together, preserving block order.
    if (ncs_arMats.is_cuda and ncs_arMats.shape[2] == 2 and (max_depth is None or max_depth >= 1)
            and N_min is None and leaf_labels is None and block_size_sodt < len(ncs_arMats)):
        pair = load_kernels(".pair", __package__, ncs_arMats.device)
        if pair is not None and pair.pair_supported(
            ncs_arMats, pos_hyper_asgns, neg_hyper_asgns, y, L + 1, block_size=block_size_sodt,
        ):
            return pair.pair_search(
                ncs_arMats, pos_hyper_asgns, neg_hyper_asgns, y, L + 1,
                method="direct" if L + 1 <= 3 else "hist", block_size=block_size_sodt,
            )
    best = (None, y.numel(), None)
    for block in ncs_arMats.split(block_size_sodt):
        result = batch_sodt_GPU(block, pos_hyper_asgns, neg_hyper_asgns, y, L, N_min, max_depth,
                                pos_hyper_asgns.device, leaf_labels, incumbent=incumbent)
        if result[0] is not None and (best[0] is None or result[1] < best[1]):
            best = result
            # Tighten only between SODT blocks to retain the within-block tie order.
            if incumbent is not None:
                incumbent = min(incumbent, int(result[1]))
    return best
