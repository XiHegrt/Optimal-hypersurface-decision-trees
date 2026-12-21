"""CUDA regression tests for many-class scoring and time-limited search."""
import unittest
from unittest.mock import patch

import torch

from . import hodt
from ._triton import load_kernels
from .sodt import scoring
from .sodt.reachable import perturb_optimal, reachable_leaves


class MulticlassTests(unittest.TestCase):
    def test_tiled_ties_and_tail(self):
        y = torch.tensor([0, 1], device="cuda")
        reachable = torch.tensor([[[True, False], [False, True]],
                                  [[False, True], [True, False]]], device="cuda")
        labels = torch.zeros((259, 2), dtype=torch.long, device="cuda")
        labels[[127, 128], 1] = 1
        labels[258, 0] = 1
        costs, rows = perturb_optimal(reachable, y, labels)
        self.assertEqual(costs.tolist(), [0, 0])
        self.assertEqual(rows.tolist(), [127, 258])

    def test_histogram_matches_broadcast(self):
        kernels = load_kernels(".fused_hist", __package__ + ".sodt", torch.device("cuda"))
        if kernels is None:
            self.skipTest("Triton unavailable")
        g = torch.Generator(device="cuda").manual_seed(123)
        signs = torch.randint(-1, 2, (6, 47), device="cuda", generator=g)
        pos, neg = (signs > 0).to(torch.int8), (signs < 0).to(torch.int8)
        trees = torch.tensor([[0, 1, 2, -2, -2, -2, -2],
                              [3, 4, 5, -2, -2, -2, -2]], device="cuda", dtype=torch.int32)
        reachable = reachable_leaves(trees, pos, neg)
        for classes in (9, 10):
            y = torch.arange(47, device="cuda") % classes
            labels = scoring.make_leaf_labels(classes, 4, y.device)
            correct = (reachable[:, None] & (labels[:, :, None] == y)[None]).any(dim=2)
            expected = (len(y) - correct.sum(-1)).min(dim=1)
            for actual in (perturb_optimal(reachable, y, labels),
                           kernels.scorer(trees, pos, neg, y, classes, 4)):
                for result, reference in zip(actual, expected):
                    self.assertTrue(torch.equal(result, reference))

    def test_incumbent_prunes_fixed_samples_and_preserves_labels(self):
        kernels = load_kernels(".fused_hist", __package__ + ".sodt", torch.device("cuda"))
        if kernels is None:
            self.skipTest("Triton unavailable")
        trees = torch.tensor([[0, 1, 2, -2, -2, -2, -2],
                              [3, 4, 5, -2, -2, -2, -2],
                              [6, 7, 8, -2, -2, -2, -2]], device="cuda", dtype=torch.int32)
        groups = torch.arange(12, device="cuda") // 3
        fixed = torch.stack((groups < 2, groups == 0, groups == 2)).to(torch.int8)
        movable = torch.zeros_like(fixed)
        same_leaf = torch.ones_like(fixed)
        pos = torch.cat((fixed, movable, same_leaf))
        neg = torch.cat((1 - fixed, movable, 1 - same_leaf))
        reachable = reachable_leaves(trees, pos, neg)
        for classes in (3, 10):
            y = torch.arange(12, device="cuda") % classes
            labels = scoring.make_leaf_labels(classes, 4, y.device)
            expected_costs, expected_rows = perturb_optimal(reachable, y, labels)
            self.assertEqual(int(expected_costs[0]), 8)
            for incumbent in (0, 1, 8, 9, len(y) + 1):
                with self.subTest(classes=classes, incumbent=incumbent):
                    costs, rows = kernels.scorer(trees, pos, neg, y, classes, 4, incumbent=incumbent)
                    bounds = torch.stack((expected_costs[0], expected_costs.new_zeros(()),
                                          expected_costs[2]))
                    pruned = bounds >= incumbent
                    self.assertTrue((expected_costs[pruned] >= incumbent).all())
                    self.assertTrue((costs[pruned] == len(y) + 1).all())
                    self.assertTrue(torch.equal(costs[~pruned], expected_costs[~pruned]))
                    self.assertTrue(torch.equal(rows[~pruned], expected_rows[~pruned]))

    def test_incumbent_end_to_end(self):
        kernels = load_kernels(".fused_hist", __package__ + ".sodt", torch.device("cuda"))
        if kernels is None:
            self.skipTest("Triton unavailable")
        g = torch.Generator(device="cuda").manual_seed(42)
        x = 2 * torch.rand((100, 2), device="cuda", dtype=torch.float64, generator=g) - 1
        y = 2 * (x[:, 0] > 0).long() + (x[:, 1] > 0).long()
        order = torch.randperm(len(x), device="cuda", generator=g)
        x, y = x[order], y[order]
        for start, size in ((0, 60), (60, 40)):
            noise = torch.randperm(size, device="cuda", generator=g)[:6] + start
            y[noise] = torch.arange(4, 10, device="cuda")
        inds = torch.randperm(60, device="cuda", generator=g).tolist()
        args = (inds, x[:60], y[:60], 3, 3, None)
        kwargs = dict(poly_degree=2, earlystop=8, block_size_sodt_vec=(512,) * 6,
                      block_size_ncs=20_000, verbose=False)
        score = hodt.map_sodt

        def unbounded(*args, **kwargs):
            kwargs["incumbent"] = None
            return score(*args, **kwargs)

        with patch.object(hodt, "map_sodt", side_effect=unbounded):
            baseline, baseline_cost = hodt.HODT(*args, **kwargs)
        pruned_count = 0
        score_histogram = kernels.scorer

        def count_pruned(*args, **kwargs):
            nonlocal pruned_count
            costs, rows = score_histogram(*args, **kwargs)
            pruned_count += int((costs > len(y[:60])).sum())
            return costs, rows

        with patch.object(kernels, "scorer", side_effect=count_pruned):
            tree, cost = hodt.HODT(*args, **kwargs)
        self.assertGreater(pruned_count, 0)
        self.assertIsNotNone(baseline)
        self.assertIsNotNone(tree)
        self.assertEqual(int(cost), int(baseline_cost))

        def signature(node):
            if node.left is None:
                return node.value
            return (node.value.tolist(), signature(node.left), signature(node.right))

        self.assertEqual(signature(tree), signature(baseline))
        predicted = tree.tree_pred(x, 2).to(y.device)
        self.assertTrue(torch.equal(predicted, baseline.tree_pred(x, 2).to(y.device)))
        self.assertEqual(int(cost), int((predicted[:60] != y[:60]).sum()))

    def test_dynamic_fallback_preserves_first_winner(self):
        trees = torch.tensor([[0, -2, -2], [1, -2, -2]], device="cuda", dtype=torch.int32)
        signs = torch.zeros((2, 10), device="cuda", dtype=torch.int8)
        y = torch.arange(10, device="cuda") % 2
        with patch.object(scoring, "_SCORING_WORKSPACE_BYTES", 1):
            self.assertEqual(scoring._tree_batch_size(10, 2, 4), 1)
            winner, cost, row = scoring.mintree_batch(trees, signs, signs, y, None, 1)
        self.assertTrue(torch.equal(winner, trees[0]))
        self.assertEqual((int(cost), int(row)), (0, 1))

    def test_expiration_keeps_first_finished_block(self):
        g = torch.Generator(device="cuda").manual_seed(17)
        x = torch.randn((40, 2), device="cuda", dtype=torch.float64, generator=g)
        y = torch.arange(40, device="cuda") % 3
        args = (range(40), x, y, 3, 3, None)
        kwargs = dict(earlystop=7, block_size_sodt_vec=(1, 1, 1), verbose=False)
        self.assertEqual(hodt.HODT(*args, **kwargs, time_limit=0), (None, 40))
        score = hodt.map_sodt
        now = 0
        def score_once(*a, **kw):
            nonlocal now
            result = score(*a, **kw)
            now = 2
            return result

        with patch.object(hodt, "perf_counter", side_effect=lambda: now), \
                patch.object(hodt, "map_sodt", side_effect=score_once) as calls:
            tree, cost = hodt.HODT(*args, **kwargs, time_limit=1)
        self.assertEqual(calls.call_count, 1)
        self.assertIsNotNone(tree)
        self.assertEqual(int(cost), int((tree.tree_pred(x, 1).to(y.device) != y).sum()))
