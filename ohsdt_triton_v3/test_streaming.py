"""CUDA regressions for ancestry streaming and block-wise tie breaking."""
import unittest
from unittest.mock import patch

import torch

from .auxfuncs import ancestry
from .sodt.search import batch_sodt_GPU, map_sodt


class StreamingTests(unittest.TestCase):
    def test_stage_blocks(self):
        rows = torch.arange(29 * 12, dtype=torch.int32, device="cuda").reshape(29, 4, 3)
        chunks = rows.split([2, 8, 4, 6, 9])
        with patch.object(ancestry, "_CONFIG_BUFFER_BYTES", 7 * 48):
            batches = list(ancestry._scoring_batches(chunks, 3, 5))
        self.assertGreater(len(batches), 1)
        self.assertTrue(all(len(batch) % 5 == 0 for batch in batches[:-1]))
        self.assertTrue(torch.equal(torch.cat(batches), rows))

    def test_pair_ties_keep_first_winning_block(self):
        # All splits tie. Smaller rule IDs in later blocks must not win.
        device = "cuda"
        matrices = torch.tensor(
            [[[i, i + 1], [0, 1], [1, 0]] for i in reversed(range(8))],
            dtype=torch.int32, device=device,
        )
        pos = torch.zeros((9, 16), dtype=torch.int8, device=device)
        neg = torch.zeros_like(pos)
        y = torch.arange(16, device=device) % 2
        expected = batch_sodt_GPU(matrices[:3], pos, neg, y, 1)
        result = map_sodt(matrices, pos, neg, y, 2, None, 1, 3)
        self.assertIsNotNone(expected[0])
        for actual, reference in zip(result, expected):
            self.assertTrue(torch.equal(actual, reference))
