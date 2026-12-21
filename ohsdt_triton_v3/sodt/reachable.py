from math import prod

import torch


def reachable_leaves(trees, positive, negative):
    """Return a [trees, leaves, samples] mask in leaf heap-index order.

    The nonempty batch uses global rule IDs, -2 for leaves, and -1 for
    unused slots. All trees have the same number of leaves. The two input
    masks mark strict signs, so a zero allows both branches.
    """
    leaves = torch.where(trees == -2)[1].reshape(trees.shape[0], -1)
    if trees.shape[1] == 1:
        return positive.new_ones((*leaves.shape, positive.shape[1]), dtype=torch.bool)

    # In one-based heap indices, shifting right moves up one level.
    levels = torch.arange(trees.shape[1].bit_length() - 1, device=trees.device)
    children_one_base = (leaves[..., None] + 1) >> levels
    parents_zero_base = ((children_one_base >> 1) - 1).clamp_min(0)
    rules = trees.gather(1, parents_zero_base.flatten(1)).reshape_as(parents_zero_base)

    rules = rules.clamp_min(0)
    is_left = children_one_base % 2 == 0
    allowed = torch.where(is_left[..., None], negative[rules] == 0, positive[rules] == 0)
    return (allowed | (children_one_base < 2)[..., None]).all(dim=2)


_LABEL_CHUNK = 128


def perturb_optimal(reachable, y, leaf_labels):
    """Return each tree's minimum error and its row in leaf_labels.

    leaf_labels contains all labelings in the same leaf order as reachable.
    A sample may pick any reachable leaf, with no minimum leaf size.
    """
    if not len(leaf_labels):
        raise ValueError("Expected at least one leaf labeling.")
    count_type = torch.int32 if y.numel() < 2**31 else torch.int64
    for start in range(0, len(leaf_labels), _LABEL_CHUNK):
        labels = leaf_labels[start:start + _LABEL_CHUNK]
        matches = labels[:, :, None] == y
        correct = (reachable[:, None] & matches[None]).any(dim=2)
        cost, row = (y.numel() - correct.sum(dim=-1, dtype=count_type)).min(dim=1)
        del matches, correct
        if start == 0:
            best_cost, best_row = cost, row
        else:
            # Earlier Cartesian rows win ties, including across tiles.
            better = cost < best_cost
            best_row = torch.where(better, start + row, best_row)
            best_cost = torch.minimum(best_cost, cost)
    return best_cost.long(), best_row


def _check_majority_shortcut(reachable, y, num_classes):
    """Return the hit mask, error lower bounds, and label row indices per tree.

    Labels are integers from 0 to num_classes - 1. Row indices refer to the
    Cartesian product of those classes. Use the row index only for hits.
    """
    num_reachable = reachable.sum(dim=1)
    fixed = num_reachable == 1
    optional = num_reachable > 1

    fixed_at_leaf = reachable & fixed[:, None, :]
    counts = y.new_zeros((*reachable.shape[:2], num_classes))
    counts.scatter_add_(2, y.expand_as(reachable), fixed_at_leaf.long())
    majority_counts, majority_classes = counts.max(dim=2)
    powers = torch.arange(reachable.shape[1] - 1, -1, -1, device=reachable.device)
    label_indices = (majority_classes * (num_classes ** powers)).sum(dim=1)

    tree_ids, sample_ids = optional.nonzero(as_tuple=True)
    matches = majority_classes[tree_ids] == y[sample_ids, None]
    correct = (reachable[tree_ids, :, sample_ids] & matches).any(dim=1)
    errors = torch.zeros(reachable.shape[0], dtype=torch.long, device=reachable.device)
    errors.scatter_add_(0, tree_ids, (~correct).long())
    shortcut = errors == 0
    lower_bounds = (~optional).sum(dim=1) - majority_counts.sum(dim=1)
    return shortcut, lower_bounds, label_indices


def _prepare_routes(reachable, y, num_classes):
    """Count fixed samples and pack the labels and options for movable samples."""
    num_reachable = reachable.sum(dim=1)
    fixed_at_leaf = reachable & (num_reachable == 1)[:, None, :]
    fixed_counts = y.new_zeros((*reachable.shape[:2], num_classes))
    fixed_counts.scatter_add_(2, y.expand_as(reachable), fixed_at_leaf.long())

    movable = num_reachable > 1
    num_movable = movable.sum(dim=1)
    max_movable = num_movable.max().item()
    tree_ids, sample_ids = movable.nonzero(as_tuple=True)
    offsets = num_movable.cumsum(dim=0) - num_movable
    positions = torch.arange(tree_ids.numel(), device=y.device) - offsets[tree_ids]
    movable_reachable = reachable.new_zeros((len(reachable), max_movable, reachable.shape[1]))
    movable_labels = y.new_zeros((len(reachable), max_movable))
    movable_reachable[tree_ids, positions] = reachable[tree_ids, :, sample_ids]
    movable_labels[tree_ids, positions] = y[sample_ids]
    return fixed_counts, movable_reachable, movable_labels


def _quota_transitions(needs):
    """Predecessor for each (remaining quota vector, assigned leaf).

    Use a mixed radix so leaves already filled by fixed samples add no states.
    The final state is the full vector of outstanding quotas.
    """
    radix = needs.long() + 1
    strides = torch.ones_like(radix)
    strides[1:] = radix[:-1].cumprod(0)
    states = torch.arange(prod(radix.tolist()), device=needs.device)[:, None]
    return states - ((states // strides) % radix > 0) * strides


def _quota_costs(previous, allowed, targets, labels, *, recover=False):
    """Suffix DP for a batch of labelings of a single tree.

    dp[tree, label, state] is the least error meeting at least these quotas.
    During recovery for a single winner, ties go to the first possible leaf.
    """
    trees, samples = targets.shape
    impossible = samples + 1
    dp = previous.new_full((trees, len(labels), len(previous)), impossible)
    dp[:, :, 0] = 0
    actions = []
    for i in reversed(range(samples)):
        errors = (labels[None] != targets[:, i, None, None]).long()
        errors.masked_fill_(~allowed[:, i, None, :], impossible)
        transitions = dp[:, :, previous] + errors[:, :, None, :]
        if recover:
            dp, choice = transitions.min(dim=-1)
            actions.append(choice[0, 0])
        else:
            dp = transitions.amin(dim=-1)
        dp.clamp_max_(impossible)
    if not recover:
        return dp[:, :, -1]

    if dp[0, 0, -1].item() == impossible:
        raise ValueError("The selected tree has no assignment that meets N_min.")
    state = previous.new_tensor([len(previous) - 1])
    path = []
    for choice in reversed(actions):
        leaf = choice.index_select(0, state)
        path.append(leaf)
        state = previous[state, leaf]
    return torch.cat(path)


def _perturb_optimal_with_n_min(
    fixed_counts, movable_reachable, movable_labels, sample_count, min_leaf_size,
):
    """Exact PyTorch fallback for trees outside the Triton scoring limits."""
    trees, leaves, classes = fixed_counts.shape
    best_costs = fixed_counts.new_full((trees,), sample_count + 1)
    best_rows = fixed_counts.new_full((trees,), -1)
    powers = torch.arange(leaves - 1, -1, -1, device=fixed_counts.device)
    label_strides = classes ** powers
    counts = movable_reachable.any(dim=2).sum(dim=1)
    needs = (min_leaf_size - fixed_counts.sum(dim=2)).clamp_min(0)
    # Trees with equal quotas use the same transition table and suffix length.
    groups, inverse = torch.cat((counts[:, None], needs), dim=1).unique(dim=0, return_inverse=True)
    for i, group in enumerate(groups):
        count = int(group[0])
        if group[1:].sum().item() > count:
            continue
        previous = _quota_transitions(group[1:])
        # Tile trees and label rows to limit the temporary transition tensor.
        capacity = max(1, (1 << 20) // previous.numel())
        label_chunk = min(classes ** leaves, capacity)
        indices = torch.where(inverse == i)[0]
        for batch in indices.split(capacity // label_chunk):
            allowed = movable_reachable[batch, :count]
            targets = movable_labels[batch, :count]
            fixed = fixed_counts[batch].transpose(1, 2)
            for start in range(0, classes ** leaves, label_chunk):
                stop = min(start + label_chunk, classes ** leaves)
                rows = torch.arange(start, stop, device=fixed.device)
                labels = rows[:, None] // label_strides % classes
                errors = _quota_costs(previous, allowed, targets, labels)
                hits = fixed.gather(1, labels.expand(len(batch), -1, -1)).sum(dim=2)
                costs = (sample_count - count - hits + errors).masked_fill(errors > count, sample_count + 1)
                cost, index = costs.min(dim=1)
                better = cost < best_costs[batch]
                best_rows[batch] = torch.where(better, start + index, best_rows[batch])
                best_costs[batch] = torch.minimum(best_costs[batch], cost)
    return best_costs, best_rows


def score_trees(reachable, y, leaf_labels, num_classes, N_min=None):
    """Return costs and label row indices, with optional leaf sizes strictly above N_min.

    Leaf labels are the Cartesian product of range(num_classes). An infeasible
    constrained tree receives cost y.numel() + 1 and label index -1.
    """
    if N_min is None:
        return perturb_optimal(reachable, y, leaf_labels)

    min_leaf_size = N_min + 1
    sample_count = y.numel()
    possible = (reachable.sum(dim=-1) >= min_leaf_size).all(dim=1)
    possible &= reachable.any(dim=1).all(dim=1)
    possible &= sample_count >= reachable.shape[1] * min_leaf_size
    tree_indices = possible.nonzero(as_tuple=True)[0]

    costs = y.new_full((len(reachable),), sample_count + 1)
    label_indices = torch.full_like(costs, -1)
    if tree_indices.numel():
        fixed_counts, movable_reachable, movable_labels = _prepare_routes(
            reachable[tree_indices], y, num_classes,
        )
        costs[tree_indices], label_indices[tree_indices] = _perturb_optimal_with_n_min(
            fixed_counts, movable_reachable, movable_labels, sample_count, min_leaf_size,
        )
    return costs, label_indices


def optimal_assignment(reachable, y, leaf_labels, N_min=None):
    """Recover optimal sample routes for one tree and its selected label row."""
    matching = reachable & (leaf_labels[:, None] == y)
    preferred = torch.where(matching.any(dim=0), matching, reachable)
    assignment = preferred.long().argmax(dim=0)
    if N_min is None:
        return assignment

    num_leaves = reachable.shape[0]
    min_leaf_size = N_min + 1
    if (assignment.bincount(minlength=num_leaves) >= min_leaf_size).all():
        return assignment

    movable = reachable.sum(dim=0) > 1
    if not movable.any():
        raise ValueError("The selected tree has no assignment that meets N_min.")
    fixed = assignment[~movable].bincount(minlength=num_leaves)
    needs = (min_leaf_size - fixed).clamp_min(0)
    previous = _quota_transitions(needs)
    assignment[movable] = _quota_costs(
        previous, reachable[:, movable].T[None], y[movable][None], leaf_labels[None], recover=True,
    )
    return assignment
