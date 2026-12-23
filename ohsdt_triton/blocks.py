"""Choose search batch sizes once from the problem shape and CUDA memory."""

from math import comb, factorial
from typing import NamedTuple
from warnings import warn

import torch

from .auxfuncs.ancestry import _CONFIG_BUFFER_BYTES
from .auxfuncs.candidates import _FIT_WORKSPACE_BYTES


class Blocks(NamedTuple):
    ncs: int
    sodt: int


def select_blocks(*, k, samples, dimension, pool_size, classes, max_depth,
                  free_bytes, weight_bytes=0, n_min=None):
    """Plan batch sizes in rows. Memory estimates exclude the existing inputs.

    weight_bytes is zero without caching, otherwise the feature element size.
    Prefix survival and the number of valid insertion orders depend on the data.
    """
    rules = comb(pool_size, dimension)
    if k < 1 or rules < k:
        raise ValueError("Block selection requires at least K rules and K >= 1")
    q = pool_size - dimension
    compact = k >= 2 and 0 < q < dimension and q <= 2
    # Three int8 assignments, int64 definition indices and optional caches.
    resident = rules * (3 * samples + (8 + weight_bytes) * dimension)
    if compact:
        resident += 8 * rules * q
    if resident > free_bytes:
        raise torch.cuda.OutOfMemoryError(
            f"Rule tables require {resident} bytes for {rules} rules, "
            f"exceeding {free_bytes} available bytes. Reduce candidate_prefix."
        )

    # Leave headroom for CUDA workspaces, fitting and scoring batch assembly.
    available = (free_bytes - resident) * 4 // 5 - _FIT_WORKSPACE_BYTES - 4 * _CONFIG_BUFFER_BYTES
    if k >= 3:
        # Compaction can momentarily keep both the old and concatenated tables.
        prefixes = sum(4 * j * (j + 1) * comb(rules, j) for j in range(1, k))
        if 2 * prefixes > available:
            warn("Retained configurations may exceed GPU memory even with small "
                 "blocks. Consider a smaller candidate_prefix.", RuntimeWarning, stacklevel=2)
        # Avoid treating the unpruned upper bound as a mandatory allocation.
        available -= min(max(0, available // 2), 2 * prefixes)

    # Keep room for overlapping generation and scoring. Existing kernels
    # limit individual unfiltered tiles to 8 MiB.
    workspace = max(1, available // 4)
    row_bytes = 4 * k * (k + 1)
    # Larger generation batches increase compaction memory on direct searches.
    ncs_limit = min(200_000, _CONFIG_BUFFER_BYTES // max(24, row_bytes))
    per_row = 2 * row_bytes + 16
    if dimension > 256 and not compact:
        # The PyTorch gather materializes full int64 sample index matrices.
        per_row += 20 * dimension * max(1, k - 1)
    ncs = max(1, min(ncs_limit, workspace // per_row))
    if k == 2:
        stage_rules = comb(pool_size - 1, min(q, dimension) - 1)
        ncs = min(ncs, stage_rules * (rules - 1))

    # The pair kernel supports reduction blocks of at most 8192 rows.
    if (k == 2 and n_min is None and max_depth >= 1 and samples <= 8192 and classes <= 8
            and (samples + 1) * 2 * rules**2 * classes**3 < 2**63):
        return Blocks(ncs, 8192)

    # Every insertion order may generate a tree. Allow for two int32 heaps,
    # their metadata and the workspace used for routing and reductions.
    heap = (1 << (min(k - 1, max_depth) + 2)) - 1
    per_tree = 8 * heap + 64 + 12 * k
    if n_min is not None or k > 9 or classes > 10 or classes ** (k + 1) > 2**20:
        per_tree += 4 * samples
    limit = max(1, min(65536, workspace // (factorial(k) * per_tree)))
    return Blocks(ncs, 1 << (limit.bit_length() - 1))


def resolve_blocks(X, classes, k, pool_size, max_depth, n_min, cache_rule_weights,
                   block_size_ncs, block_size_sodt_vec):
    """Keep explicit sizes, including the historical complement vector index."""
    samples, dimension = X.shape
    if block_size_sodt_vec is not None:
        complement = 0 < pool_size - dimension < dimension
        sodt = block_size_sodt_vec[k - 2 if complement else k - 1]
    else:
        sodt = None
    if block_size_ncs is None or sodt is None:
        free, _ = torch.cuda.mem_get_info(X.device)
        # Include unused PyTorch cache that the allocator can reclaim.
        free += torch.cuda.memory_reserved(X.device) - torch.cuda.memory_allocated(X.device)
        plan = select_blocks(
            k=k, samples=samples, dimension=dimension, pool_size=pool_size,
            classes=classes, max_depth=max_depth, free_bytes=free,
            weight_bytes=X.element_size() if cache_rule_weights else 0, n_min=n_min,
        )
        if block_size_ncs is None:
            block_size_ncs = plan.ncs
        if sodt is None:
            sodt = plan.sodt
    if int(block_size_ncs) < 1 or int(sodt) < 1:
        raise ValueError("Block sizes must be positive")
    return Blocks(int(block_size_ncs), int(sodt))
