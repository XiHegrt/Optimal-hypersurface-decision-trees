import unittest
from unittest.mock import patch

import torch

from ohsdt_triton_v3 import HODT, Tree, restart
from ohsdt_triton_v3.auxfuncs import candidates, tree


class TrainingValidationTests(unittest.TestCase):
    def setUp(self):
        self.X = torch.tensor([[0.5], [1.5], [3.0]], device="cuda", dtype=torch.float64)
        self.y = torch.tensor([0, 0, 1], device="cuda")
        self.model = Tree.array_to_tree([self.X.new_tensor([1.]), self.X.new_tensor([0.5]),
                                         0, 1, 0])
        self.slots = self.y.new_tensor([2, 4, 3])
        self.masks = torch.zeros((2, 3), dtype=torch.int8, device="cuda")

    def validate(self, cost=0, minimum=0):
        self.model._validate_training(self.X, self.y, self.slots, self.masks,
                                      torch.zeros_like(self.masks), cost, minimum)

    def test_same_label_different_leaf(self):
        self.validate()
        self.slots[:2] = self.slots[:2].flip(0)
        with self.assertRaisesRegex(ValueError, "training routes"):
            self.validate()

    def test_off_path_strict_sign(self):
        self.masks[1, 0] = 1
        with self.assertRaisesRegex(ValueError, "strict training sign"):
            self.validate()

    def test_zero_margin(self):
        self.X[2] = 2.0
        with self.assertRaisesRegex(ValueError, "strict training sign"):
            self.validate()

    def test_quota_and_objective(self):
        with self.assertRaisesRegex(ValueError, "N_min"):
            self.validate(minimum=1)
        with self.assertRaisesRegex(ValueError, "training errors"):
            self.validate(cost=1)

    def test_cached_weights_across_fit_blocks(self):
        # Fit one rule per block at a nonzero starting rank.
        cache = self.X.new_full((4, 1), -1)
        masks = [self.masks.new_empty((4, 3)) for _ in range(3)]
        definitions = self.y.new_tensor([[2], [0], [1]])
        with patch.object(candidates, "_FIT_WORKSPACE_BYTES", 1):
            candidates.gen_models_GPU(*masks, definitions, 1, self.X, rule_weights=cache)
        torch.testing.assert_close(cache, self.X.new_tensor([[-1], [1/3], [2], [2/3]]))

    def test_hodt_cache_is_opt_in(self):
        for options in ({}, {"cache_rule_weights": False}, {"cache_rule_weights": True}):
            with self.subTest(options=options), patch.object(tree, "fit_w", wraps=tree.fit_w) as fit:
                model, cost = HODT(range(3), self.X, self.y, 2, 2, 0, verbose=False, **options)
                self.assertEqual(fit.call_count, 0 if options.get("cache_rule_weights") else 1)
                pred = model.tree_pred(self.X, 1).to(self.y.device)
                self.assertEqual(int(cost), int((pred != self.y).sum()))

    def test_restart_forwards_cache_option(self):
        with patch.object(restart, "HODT", return_value=(object(), 0)) as search:
            restart.HODT_restart(self.X, self.y, 1, 1, None, total_time_limit=10,
                                 cache_rule_weights=True, verbose=False)
        self.assertIs(search.call_args.kwargs["cache_rule_weights"], True)
