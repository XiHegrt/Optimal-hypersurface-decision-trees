"""CUDA dispatch for routing and scoring arbitrary split counts."""

import torch

from .._triton import load_kernels
from .expansion import _insertion_slots


def fused_insertion_slots(trees, candidates, counts, relations, num_rules, max_depth):
    """Route valid candidate splits through partial trees in one kernel."""
    if (
        trees.is_cuda and 0 < candidates.numel() < 2**31
        and 0 <= num_rules <= 12 and isinstance(max_depth, int) and max_depth >= 0
    ):
        kernels = load_kernels("._general_kernels", __package__, trees.device)
        if kernels is not None:
            return kernels.route_candidates(trees, candidates, counts, relations, num_rules, max_depth)
    return _insertion_slots(trees, candidates, counts, relations, num_rules, max_depth)
