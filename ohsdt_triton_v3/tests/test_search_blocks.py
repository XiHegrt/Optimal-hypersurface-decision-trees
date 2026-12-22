import unittest
from unittest.mock import patch

import torch

from ohsdt_triton_v3 import HODT, _triton
from ohsdt_triton_v3.auxfuncs.ancestry import _grow_configurations
from ohsdt_triton_v3.auxfuncs.candidates import _rule_batches
from ohsdt_triton_v3.blocks import resolve_blocks, select_blocks


class SearchBlocksTests(unittest.TestCase):
    def test_memory_budget_and_explicit_sizes(self):
        def plan(k, gib):
            return select_blocks(k=k, samples=128, dimension=8, pool_size=9, classes=2,
                                 max_depth=k, free_bytes=gib << 30)

        self.assertLessEqual(plan(2, 24).sodt, 8192)
        self.assertLess(plan(6, 8).sodt, plan(6, 24).sodt)
        X = torch.empty((128, 8), device="cuda")
        self.assertEqual(resolve_blocks(X, 2, 2, 9, 2, None, False, 32, (33, 34)), (32, 33))
        self.assertEqual(resolve_blocks(X, 2, 2, 16, 2, None, False, 32, (33, 34)), (32, 34))

    def test_missing_backend(self):
        X = torch.ones((4, 2), device="cuda")
        y = torch.zeros(4, dtype=torch.long, device="cuda")
        with patch.object(_triton, "_triton_ready", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "Triton"):
                HODT(range(4), X, y, 2, 2, None)

    def test_complement_relations_match_full_definitions(self):
        generator = torch.Generator(device="cuda").manual_seed(2024)
        for q in (1, 2):
            # The first ten rules include shared omissions in the q=2 case.
            d = 257
            pool = torch.randperm(d + q + 5, device="cuda", generator=generator)[:d + q]
            count = len(pool) if q == 1 else len(pool) * (len(pool) - 1) // 2
            omitted = pool.new_empty((count, q))
            batches = _rule_batches(pool, d, q, "cuda", omitted=omitted)
            for _, stop, definitions in batches:
                if stop == 10:
                    break
            self.assertEqual(stop, 10)
            signs = torch.randint(-1, 2, (stop, d + q + 5), dtype=torch.int8,
                                  device="cuda", generator=generator)
            signs.scatter_(1, definitions[:stop], 0)
            for k in (2, 3):
                with self.subTest(q=q, k=k):
                    outputs = []
                    for indices in (None, omitted):
                        configs = [torch.empty((0, j+1, j), dtype=torch.int32) for j in range(k+1)]
                        chunks = _grow_configurations(configs, 0, stop, definitions, signs, 17,
                                                     omitted=indices)
                        outputs.append(torch.cat([chunk.to(signs.device) for chunk in chunks]))
                    self.assertTrue(torch.equal(*outputs))
