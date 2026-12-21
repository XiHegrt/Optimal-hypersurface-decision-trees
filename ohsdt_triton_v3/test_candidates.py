"""CUDA regression tests for candidate generation."""
from math import comb
import unittest
from unittest.mock import patch

import torch

from .auxfuncs import candidates
from .auxfuncs.candidates import _rule_batches, gen_models_GPU, unranking
from .auxfuncs.features import fit_w


class RuleBatchTests(unittest.TestCase):
    def test_fit_batches_with_offset(self):
        X = torch.randn(17, 3, generator=torch.Generator(device="cuda").manual_seed(42),
                        dtype=torch.float64, device="cuda")
        definitions = torch.arange(15, device="cuda").reshape(5, 3)
        expected = torch.sign(fit_w(X, definitions) @ X.T - 1)
        expected.scatter_(1, definitions, 0)
        buffers = [torch.full((8, len(X)), -2, dtype=torch.int8, device="cuda") for _ in range(3)]
        # Two rows per solve, with a final one-row batch.
        with patch.object(candidates, "_FIT_WORKSPACE_BYTES", 384), \
             patch.object(candidates, "fit_w", wraps=fit_w) as solve:
            gen_models_GPU(*buffers, definitions, 2, X)
        self.assertEqual([len(call.args[1]) for call in solve.call_args_list], [2, 2, 1])
        for actual, values in zip(buffers, (expected, expected == 1, expected == -1)):
            reference = torch.full_like(actual, -2)
            reference[2:7] = values
            self.assertTrue(torch.equal(actual, reference))

    def test_stage_order(self):
        inds = [6, 2, 9, 5, 0, 3, 1, 4, 8, 7]
        for dimension in range(1, len(inds)):
            size = min(dimension, len(inds) - dimension)
            for stages in (0, size - 1, size, size + 1, len(inds)):
                with self.subTest(dimension=dimension, stages=stages):
                    seen = 0
                    for stage, (start, stop, definitions) in enumerate(
                        _rule_batches(inds, stages, dimension, size, "cuda"), 1
                    ):
                        self.assertEqual((start, stop), (comb(stage - 1, size), comb(stage, size)))
                        expected = []
                        for rank in range(stop):
                            row = unranking(rank, len(inds), size, inds)
                            if size != dimension:
                                row = [i for i in inds if i not in row]
                            expected.append(row)
                        self.assertEqual(definitions[:stop].tolist(), expected)
                        seen = stage
                    self.assertEqual(seen, stages)

    def test_candidate_memory(self):
        # The old generator retains all subset sizes even for these 153 rules.
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        for _, stop, definitions in _rule_batches(range(32), 18, 16, 16, "cuda"):
            pass
        self.assertEqual(stop, 153)
        self.assertEqual(definitions.shape, (153, 16))
        self.assertLess(torch.cuda.max_memory_allocated() - baseline, 4 * 1024**2)

    def test_chunk_boundary(self):
        inds = list(range(54))
        for start, stop, definitions in _rule_batches(inds, 29, 6, 6, "cuda"):
            pass
        # The final stage spans more than one generation chunk.
        self.assertGreater(stop - start, 65536)
        for rank in (start, start + 65535, start + 65536, stop - 1):
            self.assertEqual(definitions[rank].tolist(), unranking(rank, len(inds), 6, inds))
