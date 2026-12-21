from collections import deque

import torch

from ..sodt.reachable import optimal_assignment, reachable_leaves
from ..sodt.scoring import leaf_class_counts, leaf_memberships
from .candidates import unranking
from .features import embedding, fit_w


def calculate_pred(t, y, pos_hyper_asgns, neg_hyper_asgns):
    """Choose the majority label in each leaf, ordered by its array index."""
    local_tree = t.clone()
    local_tree[t >= 0] = torch.arange(pos_hyper_asgns.shape[0], dtype=t.dtype, device=t.device)
    memberships = leaf_memberships(local_tree[None], pos_hyper_asgns, neg_hyper_asgns)
    counts = leaf_class_counts(memberships[0], y, y.max().item())
    return counts.argmax(dim=-1).to(t.dtype)


def _perturb_weights(X, definitions, weights, tree, assigned_leaves, positive, negative):
    """Realize the chosen routes while preserving strict signs at each split."""
    depth = torch.arange(tree.numel().bit_length() - 1, device=X.device)
    children = (assigned_leaves[None, :] + 1) >> depth[:, None]
    parents = (children >> 1) - 1
    split_slots = torch.where(tree >= 0)[0]
    on_path = parents[None, :, :] == split_slots[:, None, None]
    left_child = children % 2 == 0
    goes_left = (on_path & left_child).any(dim=1)
    goes_right = (on_path & ~left_child).any(dim=1)

    # Prescribe unit signs at defining samples with the threshold held at 1.
    target_signs = 2 * goes_left.gather(1, definitions).to(X.dtype) - 1
    directions = torch.linalg.solve(X[definitions], target_signs[..., None]).squeeze(-1)
    scores = weights @ X.T - 1
    changes = directions @ X.T
    strict = positive.bool() | negative.bool()
    limits = (scores.abs() / changes.abs()).masked_fill(~strict | (changes == 0), torch.inf)
    steps = 0.5 * limits.amin(dim=1, keepdim=True).clamp(max=1)
    perturbed = weights + steps * directions

    scores = perturbed @ X.T - 1
    wrong_left = (positive.bool() | goes_left) & ~(scores > 0)
    wrong_right = (negative.bool() | goes_right) & ~(scores < 0)
    if (wrong_left | wrong_right).any():
        raise ValueError("The fitted perturbation could not realize the selected training routes.")
    return perturbed


def decode_tree(X_embed, t, y, definitions, pos_asgns, neg_asgns, *, leaf_labels=None, N_min=None,
                weights=None, return_assignment=False):
    """Decode a heap tree, optionally returning each sample's selected leaf slot."""
    split_slots = torch.where(t >= 0)[0]
    assigned_leaves = None
    if leaf_labels is None:
        weights = fit_w(X_embed, definitions.to(X_embed.device)).to(t.device)
        leaf_labels = calculate_pred(t, y, pos_asgns, neg_asgns)
    else:
        X_embed = X_embed.to(device=t.device, dtype=torch.float64)
        definitions = definitions.to(t.device)
        weights = fit_w(X_embed, definitions) if weights is None else weights.to(X_embed)
        if split_slots.numel():
            local_tree = t.clone()
            local_tree[split_slots] = torch.arange(len(split_slots), dtype=t.dtype, device=t.device)
            reachable = reachable_leaves(local_tree[None], pos_asgns, neg_asgns)[0]
            leaf_slots = torch.where(t == -2)[0]
            assignment = optimal_assignment(reachable, y, leaf_labels, N_min)
            assigned_leaves = leaf_slots[assignment]
            weights = _perturb_weights(
                X_embed, definitions, weights, t, assigned_leaves, pos_asgns, neg_asgns
            )

    labeled = t.clone()
    labeled[t == -2] = leaf_labels.to(t.dtype)
    values = labeled.tolist()
    for slot, weight in zip(split_slots.tolist(), weights):
        values[slot] = weight
    return (values, assigned_leaves) if return_assignment else values


def unrank_tree(X, poly_degree, t, y, inds, K, pos_asgns, neg_asgns):
    X_embed = embedding(X, poly_degree)
    dimension = X_embed.shape[1]
    definitions = torch.tensor(
        [unranking(rank, len(inds), dimension, inds) for rank in t[t >= 0].tolist()],
        dtype=torch.long, device=X_embed.device,
    )
    return decode_tree(X_embed, t, y, definitions, pos_asgns, neg_asgns)


class Tree:
    """A binary tree with split-weight tensors and integer class labels."""

    def __init__(self, value):
        self.value = value
        self.left = None
        self.right = None

    @staticmethod
    def array_to_tree(arr):
        def build(index):
            if index >= len(arr):
                return None
            value = arr[index]
            if not isinstance(value, torch.Tensor) and value < 0:
                return None

            node = Tree(value)
            node.left = build(2 * index + 1)
            node.right = build(2 * index + 2)
            return node

        return build(0)

    def _features(self, X, poly_degree):
        if isinstance(self.value, torch.Tensor):
            X = X.to(self.value.device)
            return embedding(X, poly_degree).to(self.value.dtype)
        return embedding(X, poly_degree)

    @torch.no_grad()
    def _validate_training(self, features, y, assigned_leaves, positive, negative, cost, N_min):
        """Replay the returned tree in heap order, including off-path strict signs."""
        slots = torch.zeros_like(assigned_leaves)
        predictions = torch.empty_like(y)
        pending = deque([(self, 0)])
        valid = torch.ones((), dtype=torch.bool, device=y.device)
        counts = []
        rule = 0
        while pending:
            node, slot = pending.popleft()
            arriving = slots == slot
            if node.left is None:
                predictions.masked_fill_(arriving, node.value)
                if N_min is not None:
                    counts.append(arriving.sum())
                continue

            # GEMM can round differently from _leaf_for. Keep the scalar dots
            # on device and branch on masks without a host sync per sample.
            scores = torch.stack([torch.dot(node.value, row) for row in features]) - 1
            left, right = scores > 0, scores < 0
            valid &= torch.isfinite(scores).all()
            valid &= (~arriving | left | right).all()
            valid &= (~positive[rule].bool() | left).all()
            valid &= (~negative[rule].bool() | right).all()
            rule += 1
            child = 2 * slot + 1
            slots = torch.where(arriving, child + right.long(), slots)
            pending.extend(((node.left, child), (node.right, child + 1)))

        if not valid:
            raise ValueError("The returned tree violates a required strict training sign.")
        if not torch.equal(slots, assigned_leaves):
            raise ValueError("The returned tree does not realize the selected training routes.")
        if N_min is not None and (torch.stack(counts) <= N_min).any():
            raise ValueError("The returned tree violates N_min on the training samples.")
        actual = int((predictions != y).sum())
        if actual != cost:
            raise ValueError(f"The returned tree has {actual} training errors, expected {cost}.")

    def _leaf_for(self, sample):
        node, depth = self, 0
        while node.left is not None or node.right is not None:
            left = torch.sign(torch.dot(node.value, sample) - 1) >= 0
            node = node.left if left else node.right
            depth += 1
        return node, depth

    def tree_pred(self, X, poly_degree):
        labels = [self._leaf_for(sample)[0].value for sample in self._features(X, poly_degree)]
        return torch.tensor(labels, dtype=torch.int64)

    def print_tree(self, level=0, prefix="Root: "):
        print("  " * level + prefix + str(self.value))
        if self.left:
            self.left.print_tree(level + 1, "L--- ")
        if self.right:
            self.right.print_tree(level + 1, "R--- ")

    def max_depth(self):
        """Return the maximum depth of a leaf."""
        left = self.left.max_depth() if self.left else -1
        right = self.right.max_depth() if self.right else -1
        return max(left, right) + 1

    def _leaf_depths(self, depth):
        if self.left is None and self.right is None:
            yield depth
        if self.left:
            yield from self.left._leaf_depths(depth + 1)
        if self.right:
            yield from self.right._leaf_depths(depth + 1)

    def average_depth(self):
        """Return the mean depth over all leaves."""
        depths = list(self._leaf_depths(0))
        return sum(depths) / len(depths)

    def expected_depth(self, X, poly_degree):
        """Return the mean leaf depth reached by the supplied samples."""
        if X is None or X.shape[0] == 0:
            return 0
        return sum(self._leaf_for(sample)[1] for sample in self._features(X, poly_degree)) / X.shape[0]
