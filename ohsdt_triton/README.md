
## Triton search options

For `D` input features and polynomial degree `M >= 1`, the embedded dimension is $G = \binom{D+M}{M} - 1$. Exhaustive enumeration considers $\binom{N}{G}$ possible defining combinations. The search over sets of `K` rules can grow rapidly with the sample count, dimension, degree and tree size.

To reduce the search cost, use `candidate_prefix` to define rules from the first `m` entries of `inds`. Every candidate tree is still scored on the full training set. For example, with two input features and `poly_degree=2`, the embedded dimension is five. A pool of seven samples defines 21 candidate rules.

```python
tree, objective = HODT(
    range(len(X)), X, y,
    K=2, max_depth=3, N_min=None,
    poly_degree=1, candidate_prefix=4,
    time_limit=30, device="cuda",
)
```

| Parameter | Meaning |
| --- | --- |
| `candidate_prefix=None` | Use all entries of `inds` to define split rules. An integer restricts the candidate pool. |
| `time_limit=None` | Optional soft time budget, in seconds. |
| `try_direct=True` | Try to construct a tree attaining the leaf-count lower bound before enumeration. Set to `False` for enumeration only. |
| `cache_rule_weights=False` | Cache fitted rule weights when `True`, at the cost of additional GPU memory. |

A restricted pool or a time limit can produce a partial search. The direct-construction routine uses all training samples and can terminate immediately if it verifies a tree attaining the objective lower bound. Time limits are soft because GPU batches and final tree reconstruction may extend beyond the deadline.

### Random restarts

With a restricted candidate pool, `HODT_restart` shuffles the sample indices between searches and returns the best tree found within a shared time budget.

```python
from ohsdt_triton.restart import HODT_restart

tree, objective, history = HODT_restart(
    X, y, K=2, max_depth=3, N_min=None,
    poly_degree=1, candidate_prefix=4,
    total_time_limit=60, seed=2024, device="cuda",
)
```

The `history` records the objective, runtime, GPU memory usage and status of each run. A full candidate pool requires only one run. You can also run `python -m ohsdt_triton.restart` directly.

See the [Triton README](ohsdt_triton/README.md) for details on scoring, reconstruction, memory use and advanced search options.
