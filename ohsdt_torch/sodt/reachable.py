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


def perturb_optimal(reachable, y, leaf_labels):
    """Return each tree's minimum error and its row in leaf_labels.

    leaf_labels contains all labelings in the same leaf order as reachable.
    A sample may pick any reachable leaf, with no minimum leaf size.
    """
    label_matches = leaf_labels[:, :, None] == y[None, None, :]
    correct = (reachable[:, None, :, :] & label_matches[None, :, :, :]).any(dim=2)
    best_costs, best_label_indices = (y.numel() - correct.sum(dim=-1)).min(dim=1)
    return best_costs, best_label_indices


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


def _route_counts(fixed_counts, movable_reachable, movable_labels, min_leaf_size):
    """Return the routes, resulting class counts, and feasibility of each route."""
    batch_size, num_leaves, num_classes = fixed_counts.shape
    num_movable = movable_labels.shape[1]
    if num_movable:
        leaf_ids = torch.arange(num_leaves, device=fixed_counts.device)
        routes = torch.cartesian_prod(*([leaf_ids] * num_movable)).reshape(-1, num_movable)
    else:
        # There is one assignment for an empty set of movable samples.
        routes = movable_labels.new_empty((1, 0))
    allowed = movable_reachable.gather(2, routes.T.expand(batch_size, -1, -1)).all(dim=1)

    classes_by_leaf = routes * num_classes + movable_labels[:, None, :]
    counts = fixed_counts.flatten(1)[:, None, :].expand(-1, len(routes), -1).clone()
    counts.scatter_add_(2, classes_by_leaf, torch.ones_like(classes_by_leaf))
    counts = counts.reshape(batch_size, len(routes), num_leaves, num_classes)
    feasible = allowed & (counts.sum(dim=3) >= min_leaf_size).all(dim=2)
    return routes, counts, feasible


def _perturb_optimal_with_n_min(
    fixed_counts, movable_reachable, movable_labels, sample_count, min_leaf_size,
):
    """Score every candidate under the leaf-size constraint."""
    _, num_leaves, num_classes = fixed_counts.shape
    impossible_cost = sample_count + 1
    best_costs = fixed_counts.new_full((len(fixed_counts),), impossible_cost)
    best_label_indices = fixed_counts.new_full((len(fixed_counts),), -1)
    powers = torch.arange(num_leaves - 1, -1, -1, device=fixed_counts.device)
    label_strides = num_classes ** powers
    movable_counts = movable_reachable.any(dim=2).sum(dim=1)

    for num_movable in movable_counts.unique().tolist():
        group = (movable_counts == num_movable).nonzero(as_tuple=True)[0]
        _, counts, feasible = _route_counts(
            fixed_counts[group], movable_reachable[group, :num_movable],
            movable_labels[group, :num_movable], min_leaf_size,
        )
        majority_counts, majority_classes = counts.max(dim=3)
        costs = (sample_count - majority_counts.sum(dim=2)).masked_fill(~feasible, impossible_cost)
        group_costs = costs.amin(dim=1)

        label_indices = (majority_classes * label_strides).sum(dim=2)
        group_labels = label_indices.masked_fill(
            costs != group_costs[:, None], num_classes ** num_leaves
        ).amin(dim=1)
        best_costs[group] = group_costs
        best_label_indices[group] = group_labels.masked_fill(group_costs == impossible_cost, -1)
    return best_costs, best_label_indices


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
    fixed_counts = y.new_zeros((num_leaves, y.max().item() + 1))
    fixed_counts.scatter_add_(
        1, y.expand_as(reachable), (reachable & ~movable).long()
    )
    routes, counts, feasible = _route_counts(
        fixed_counts[None], reachable[:, movable].T[None], y[movable][None], min_leaf_size,
    )
    if not feasible.any():
        raise ValueError("The selected tree has no assignment that meets N_min.")
    correct = counts[0].gather(2, leaf_labels.expand(len(routes), -1)[..., None]).sum(dim=(1, 2))
    best = correct.masked_fill(~feasible[0], -1).argmax()
    assignment[movable] = routes[best]
    return assignment
