import torch

if __package__:
    from .expansion import _extend_trees, _insertion_slots, _unique_trees
    from .scoring import make_leaf_labels, mintree_batch
else:
    # Code Runner can execute this file directly.
    from expansion import _extend_trees, _insertion_slots, _unique_trees
    from scoring import make_leaf_labels, mintree_batch


def batch_sodt_GPU(
    ncs_arMats, pos_hyper_asgns, neg_hyper_asgns, y, L,
    Nmin=None, max_depth=None, device="cuda", leaf_labels=None,
):
    """Return the lowest-cost tree across a batch of fixed rule combinations.

    Each item of ncs_arMats has shape (K + 1, K). Its first row lists the
    global rule IDs and the remaining rows give their pairwise ancestry
    relations. A positive relation routes the candidate left, a negative
    relation routes it right, and zero blocks insertion through that node.
    L is the maximum class label. Return the heap row, reachable-leaf
    error, and row index into leaf_labels.
    """
    matrices = ncs_arMats.to(device)
    batch_size, _, K = matrices.shape
    if not batch_size:
        return None, y.numel(), None

    max_depth = K if max_depth is None else max_depth
    combinations = matrices[:, 0].to(torch.int32)
    relations = matrices[:, 1:].to(torch.int8)
    candidates = torch.arange(K, dtype=torch.int32, device=device).expand(batch_size, 1, K)
    trees = combinations.new_full((batch_size, 1, 1), -1)
    counts = combinations.new_ones(batch_size)

    for num_rules in range(K):
        slots, valid = _insertion_slots(trees, candidates, counts, relations, num_rules, max_depth)
        tree_size = 2 ** (min(num_rules, max_depth) + 2) - 1
        trees, candidates, counts = _extend_trees(trees, candidates, slots, valid, tree_size)
        if not trees.shape[1]:
            return None, y.numel(), None

    trees = _unique_trees(trees, combinations, counts)
    return mintree_batch(trees, pos_hyper_asgns, neg_hyper_asgns, y, Nmin, L, leaf_labels)


def map_sodt(
    ncs_arMats, pos_hyper_asgns, neg_hyper_asgns, y, max_depth, N_min, L,
    block_size_sodt, leaf_labels=None,
):
    """Find the best tree over all blocks of nested combinations."""
    if leaf_labels is None:
        leaf_labels = make_leaf_labels(L + 1, ncs_arMats.shape[-1] + 1, y.device)
    best_tree, best_cost, best_label = None, y.numel(), None
    for block in ncs_arMats.split(block_size_sodt):
        tree, cost, label = batch_sodt_GPU(
            block, pos_hyper_asgns, neg_hyper_asgns, y, L,
            Nmin=N_min, max_depth=max_depth, device=pos_hyper_asgns.device,
            leaf_labels=leaf_labels,
        )
        if tree is not None and (best_tree is None or cost < best_cost):
            best_tree, best_cost, best_label = tree, cost, label
    return best_tree, best_cost, best_label


if __name__ == "__main__":
    device = torch.device("cuda")
    max_depth = 1  # Internal-node depth, with the root at depth zero.
    Nmin = None

    x = torch.arange(6, device=device)
    y = torch.tensor([0, 0, 1, 1, 0, 0], device=device)
    thresholds = torch.tensor([1.5, 2.5, 3.5], device=device)
    combinations = torch.tensor([[0, 1], [0, 2]], dtype=torch.int32, device=device)
    distances = x - thresholds[:, None]
    positive = (distances > 0).to(torch.int8)  # Left child.
    negative = (distances < 0).to(torch.int8)  # Right child.
    # Entry [i, j] gives the side of rule i on which rule j lies.
    selected = thresholds[combinations]
    relations = (selected[:, None, :] - selected[:, :, None]).sign().to(torch.int8)
    matrices = torch.cat((combinations[:, None, :], relations), dim=1)

    print("Samples", x.tolist())
    print("Labels", y.tolist())
    print("Thresholds by global rule ID", thresholds.tolist())
    print("Rule combinations and ancestry matrices", matrices.tolist())

    batch_size, K = combinations.shape
    candidates = torch.arange(K, dtype=torch.int32, device=device).expand(batch_size, 1, K)
    trees = combinations.new_full((batch_size, 1, 1), -1)
    print("Initial trees with local rule IDs", trees.tolist())
    counts = combinations.new_ones(batch_size)

    # Tree arrays use heap indices. A leaf is -2 and an unused slot is -1.
    for num_rules in range(K):
        slots, valid = _insertion_slots(trees, candidates, counts, relations, num_rules, max_depth)
        print(f"\nSplits already inserted = {num_rules}")
        print("Candidate local IDs", candidates.tolist())
        print("Insertion slots", slots.tolist())
        print("Valid insertions", valid.tolist())

        tree_size = 2 ** (min(num_rules, max_depth) + 2) - 1
        trees, candidates, counts = _extend_trees(trees, candidates, slots, valid, tree_size)
        print("Expanded trees with local rule IDs", trees.tolist())
        print("Tree counts per combination", counts.tolist())

    best_tree, cost, label = batch_sodt_GPU(
        matrices, positive, negative, y, L=1, Nmin=Nmin, max_depth=max_depth, device=device
    )
    print("\nBest tree with global rule IDs", best_tree)
    print("Misclassifications", int(cost))
    print("Leaf label row", label)
