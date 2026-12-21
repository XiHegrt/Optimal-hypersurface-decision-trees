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
