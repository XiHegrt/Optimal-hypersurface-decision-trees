"""CUDA checks for exact scoring and decoding under minimum leaf sizes."""
import unittest
from unittest.mock import patch

import torch

from ._triton import load_kernels
from .sodt.reachable import optimal_assignment, score_trees


class ConstrainedTests(unittest.TestCase):
    def compare_scores(self, masks, y, leaves, minimum, expected):
        bits = torch.arange(leaves, device=y.device)[:, None]
        reachable = ((masks[:, None] >> bits) & 1).bool()
        reference = score_trees(reachable, y, None, 2, N_min=minimum)
        for values, wanted in zip(reference, expected):
            self.assertEqual(values.tolist(), wanted)

        kernels = load_kernels(".constrained", __package__ + ".sodt", y.device)
        if kernels is not None:
            actual = kernels.score_masks(masks, y, 2, leaves, minimum)
            for values, wanted in zip(actual, expected):
                self.assertEqual(values.tolist(), wanted)

    def test_mixed_batch(self):
        # Same batch includes satisfied quotas, small enumeration, large DP,
        # an unreachable sample and two leaves competing for five samples.
        masks = torch.tensor([
            [1] * 16 + [2] * 6 + [4] * 6,
            [1] * 20 + [2] * 2 + [4] * 2 + [7] * 4,
            [7] * 28,
            [0] + [7] * 27,
            [1] * 23 + [6] * 5,
            [3] * 14 + [4] * 14,
        ], device="cuda", dtype=torch.int32)
        y = torch.zeros(28, device="cuda", dtype=torch.long)
        with patch.object(torch, "cartesian_prod", side_effect=AssertionError):
            self.compare_scores(masks, y, 3, 2, ([0, 0, 0, 29, 29, 0], [0, 0, 0, -1, -1, 0]))
            reachable = torch.ones((3, 28), device=y.device, dtype=torch.bool)
            route = optimal_assignment(reachable, y, y[:3], N_min=2)
            self.assertEqual(route.tolist(), [0] * 22 + [1] * 3 + [2] * 3)

    def test_warp_and_reference_state_sizes(self):
        # Full quotas require 9, 64, 256 and 625 states, respectively.
        for leaves, minimum in [(2, 1), (3, 2), (4, 2), (4, 3)]:
            with self.subTest(leaves=leaves, minimum=minimum):
                masks = torch.full((1, 28), (1 << leaves) - 1, device="cuda", dtype=torch.int32)
                y = torch.zeros(28, device="cuda", dtype=torch.long)
                y[:minimum + 1] = 1
                self.compare_scores(masks, y, leaves, minimum, ([0], [1]))
                y[minimum] = 0
                self.compare_scores(masks, y, leaves, minimum, ([1], [0 if minimum == 1 else 1]))

    def test_joint_quota_infeasible(self):
        reachable = torch.zeros((3, 28), device="cuda", dtype=torch.bool)
        reachable[0, :23] = True
        reachable[1:, 23:] = True
        y = torch.zeros(28, device="cuda", dtype=torch.long)
        with self.assertRaises(ValueError):
            optimal_assignment(reachable, y, y[:3], N_min=2)
