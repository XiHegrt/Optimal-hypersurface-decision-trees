import torch

if __package__:
    from .reachable import reachable_leaves, score_trees
else:
    from reachable import reachable_leaves, score_trees


def leaf_memberships(trees, pos_hyper_asgns, neg_hyper_asgns):
    """Intersect the split assignments on each leaf's path to the root."""
    leaf_slots = torch.where(trees == -2)[1].reshape(trees.shape[0], -1)
    memberships = pos_hyper_asgns.new_ones((*leaf_slots.shape, pos_hyper_asgns.shape[1]))

    while leaf_slots.any():
        active = leaf_slots > 0
        is_left = leaf_slots % 2 == 1
        leaf_slots[active] = (leaf_slots[active] - 1) // 2
        for mask, assignments in (
            (active & is_left, pos_hyper_asgns), (active & ~is_left, neg_hyper_asgns)
        ):
            tree_ids, leaf_ids = torch.where(mask)
            rules = trees[tree_ids, leaf_slots[tree_ids, leaf_ids]]
            memberships[mask] &= assignments[rules]
    return memberships


def leaf_class_counts(memberships, y, max_label):
    counts = torch.zeros(
        (*memberships.shape[:-1], max_label + 1), dtype=torch.int32, device=memberships.device
    )
    return counts.scatter_add_(-1, memberships * y, memberships.to(counts.dtype))


def batch_costs(pred_mats, y, L: int):
    """Count misclassifications under majority voting in each leaf."""
    counts = leaf_class_counts(pred_mats, y, L)
    return (counts.sum(dim=-1) - counts.amax(dim=-1)).sum(dim=-1)


def make_leaf_labels(num_classes, num_leaves, device):
    """Enumerate leaf-label rows in lexicographic order."""
    classes = torch.arange(num_classes, device=device)
    return torch.cartesian_prod(*([classes] * num_leaves)).reshape(-1, num_leaves)


def mintree_batch(ts_stack, pos_hyper_asgns, neg_hyper_asgns, y, N_min, L, leaf_labels=None):
    """Return the winning heap row, reachable-leaf error, and label row index."""
    if not len(ts_stack):
        return None, y.numel(), None
    if leaf_labels is None:
        num_leaves = (ts_stack[0] == -2).sum().item()
        leaf_labels = make_leaf_labels(L + 1, num_leaves, y.device)

    scores = []
    label_indices = []
    for block in ts_stack.split(500):
        reachable = reachable_leaves(block, pos_hyper_asgns, neg_hyper_asgns)
        block_costs, block_labels = score_trees(reachable, y, leaf_labels, L + 1, N_min=N_min)
        scores.append(block_costs)
        label_indices.append(block_labels)
    costs, labels = torch.cat(scores), torch.cat(label_indices)
    best = costs.argmin()
    if labels[best] == -1:
        return None, y.numel(), None
    return ts_stack[best], costs[best], labels[best]
