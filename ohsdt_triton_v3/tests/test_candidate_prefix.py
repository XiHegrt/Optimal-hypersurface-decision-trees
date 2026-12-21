import unittest
from math import inf
from unittest.mock import patch

import torch

from ohsdt_triton_v3 import hodt, restart


class CandidatePrefixTests(unittest.TestCase):
    def setUp(self):
        self.X = torch.tensor(
            [[2, 2], [3, 2], [0, 1], [-1, -2], [1, 0], [-2, -1], [1, 1], [2, 3], [-2, -3]],
            dtype=torch.float64, device="cuda",
        )
        self.y = torch.tensor([1, 1, 0, 0, 1, 0, 1, 1, 0], device="cuda")
        self.inds = [4, 2, 6, 7, 1, 0, 3, 5, 8]

    def test_complements_only_omit_pairs_from_prefix(self):
        X = torch.zeros((145, 14), dtype=torch.float64, device="cuda")
        y = torch.zeros(145, dtype=torch.long, device="cuda")
        inds = list(reversed(range(145)))
        # Inspect every definition before fitting, independent of early wins.
        with patch.object(hodt, "gen_models_GPU") as fit, patch.object(
            hodt, "_grow_configurations", return_value=()
        ):
            hodt.HODT(inds, X, y, 2, 2, None, poly_degree=2, candidate_prefix=121, verbose=False)
        self.assertEqual(fit.call_args.args[0].shape, (7260, 145))
        definitions = torch.cat([call.args[3] for call in fit.call_args_list])
        self.assertEqual(definitions.shape, (7260, 119))
        present = torch.zeros((7260, 145), dtype=torch.bool, device="cuda")
        present.scatter_(1, definitions, True)
        pool = present[:, inds[:121]]
        self.assertTrue((pool.sum(dim=1) == 119).all())
        pairs = (~pool).nonzero()[:, 1].reshape(-1, 2)
        self.assertEqual((121 * pairs[:, 0] + pairs[:, 1]).unique().numel(), 7260)

    def test_suffix_labels_change_full_objective(self):
        # For all three rules, the three positive-quadrant suffix samples
        # are strictly on one side and the negative-quadrant ones on the other.
        for errors in (1, 2):
            y = self.y.clone()
            y[:errors] = 0
            for n_min in (None, 2):
                with self.subTest(errors=errors, n_min=n_min):
                    tree, cost = hodt.HODT(
                        self.inds, self.X, y, 1, 1, n_min, candidate_prefix=3, verbose=False,
                    )
                    self.assertEqual(int(cost), errors)
                    pred = tree.tree_pred(self.X, 1).to(y.device)
                    self.assertEqual(int((pred != y).sum()), errors)

    def test_pool_boundaries(self):
        def search(prefix, k=1):
            return hodt.HODT(
                self.inds, self.X, self.y, k, k, None, candidate_prefix=prefix, verbose=False,
            )

        with self.assertRaises(ValueError):
            search(-1)
        self.assertEqual(search(1), (None, inf))
        self.assertEqual(search(2, 2), (None, inf))
        self.assertEqual(int(search(2)[1]), 0)
        with patch.object(hodt, "_rule_batches", return_value=()) as batches:
            for prefix in (None, len(self.inds) + 1):
                search(prefix)
                self.assertEqual(batches.call_args.args[0], self.inds)

    def test_restart_resamples_indices_and_keeps_full_training_data(self):
        with patch.object(restart, "HODT", side_effect=[(object(), 1), (object(), 0)]) as search:
            _, cost, history = restart.HODT_restart(
                self.X, self.y, 1, 1, None, candidate_prefix=3, total_time_limit=60, verbose=False,
            )
        self.assertEqual(cost, 0)
        self.assertEqual([row["candidate_prefix"] for row in history], [3, 3])
        first, second = search.call_args_list
        self.assertNotEqual(set(first.args[0][:3]), set(second.args[0][:3]))
        for call in search.call_args_list:
            self.assertIs(call.args[1], self.X)
            self.assertIs(call.args[2], self.y)
            self.assertEqual(call.kwargs["candidate_prefix"], 3)

    def test_direct_enumeration_uses_ordered_prefix(self):
        with patch.object(hodt, "gen_models_GPU") as fit, patch.object(
            hodt, "_grow_configurations", return_value=()
        ):
            hodt.HODT(self.inds, self.X, self.y, 2, 2, None, candidate_prefix=4, verbose=False)
        definitions = torch.cat([call.args[3] for call in fit.call_args_list])
        self.assertEqual(definitions.shape, (6, 2))
        self.assertEqual(set(definitions.flatten().tolist()), set(self.inds[:4]))
