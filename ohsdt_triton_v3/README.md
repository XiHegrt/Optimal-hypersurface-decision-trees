# Optimal Hypersurface Decision Trees v3

Import `HODT` and `Tree` from `ohsdt_triton_v3`. HODT selects leaf
labels by minimizing the exact reachable-leaf error, then perturbs the
winning splits to realize the selected routes. With `N_min`, every leaf
must receive strictly more than `N_min` samples.

## Candidate pool and objective

`HODT(..., candidate_prefix=m)` draws split definitions from the first
`m` entries of the ordered `inds`. With embedded dimension `d`, there are
`C(min(m, len(inds)), d)` possible rules. Complement enumeration uses this
same pool. Every rule is evaluated on **all rows of X and y**, including
samples outside the prefix. Leaf constraints and tree reconstruction also
use the full training set.

Both `HODT` and `HODT_restart` accept the keyword `cache_rule_weights`.

- `False` (default) saves device memory by refitting the winning rules in
  float64. A different solve batch or precision can change near-zero signs.
- `True` reuses the fitted search weights during reconstruction. It reserves
  one row of `d` values per rule in the feature dtype. For 45,150 rules and
  299 float64 features this adds about 103 MiB. Caching avoids a second fit
  but cannot guarantee that a strict perturbation exists in finite precision.

Both modes still solve for the perturbation directions and verify the result.
Before returning a tree, HODT replays prediction on the training rows with
the same dot products as `Tree.tree_pred`. A strict sign violation, a change
of leaf (even between equal labels), a leaf quota violation or an error
count different from the search objective raises `ValueError`.

For example, given 145 training rows with 14 features, this search uses
119 quadratic features and at most `C(121, 119) = 7,260` rules. A two-split
search can evaluate many more rule pairs.

```python
tree, objective = HODT(
    inds, X, y, K=2, max_depth=2, N_min=None,
    poly_degree=2, candidate_prefix=121,
)
```

`candidate_prefix=None` uses all indices. Negative lengths are invalid.
A pool of exactly `d` samples defines one rule. If the pool cannot supply
`K` distinct rules, HODT returns `(None, inf)`. Each `HODT_restart` search
shuffles the indices and records the effective `candidate_prefix` in its
history. A full pool requires only one search.

The example CSV loader `load_dataset(path, device, noise_std=1e-4)` adds
Gaussian noise to normalized features before embedding, using NumPy seed
2024. This helps avoid numerical failures when realizing quadratic splits.
Changing the scale can change the fitted tree and objective. Use
`noise_std=1e-8` to reproduce the previous preprocessing or `0` to disable
noise. HODT and HODT_restart add no noise to the supplied tensors.

## Search and scoring

For a prefix of length `m`, let `R = C(m, d)`. Before ancestry filtering,
the counts for one, two and three splits are `R`, `C(R, 2)` and `C(R, 3)`.
At `m = d + 1` these grow as O(d), O(d²) and O(d³). At `m = d + 2` they
grow as O(d²), O(d⁴) and O(d⁶). These counts exclude fitting and scoring.
When the complement has one or two entries and is smaller than the
definition, the ancestry kernels use it to skip shared defining points.
Points omitted by both rules contribute to neither direction.

Before each search, HODT chooses the generation and scoring batch sizes
using available CUDA memory, the rule tables, tree depth, class count and
estimated tree expansion. Both size arguments default to `None`. A supplied
`block_size_ncs` or `block_size_sodt_vec` takes precedence. The vector uses
the existing index `K - 2` for complement enumeration and `K - 1` otherwise.
Different scoring blocks may break ties differently or affect timed runs.
For K ≥ 3, retained partial configurations can exceed available memory
even with small batches. The planner warns when the upper bound is large.

The CUDA path scores unconstrained two-split trees directly from rule
pairs. For general K it combines reachability and histogram accumulation.
Candidate generation enumerates only combinations of the required size,
preserving rule ranks, ancestry filtering, depth limits and early stopping.

With `N_min=None`, the general Triton histogram scorer accepts up to 10
classes and at most 2^20 leaf labelings. The PyTorch fallback scores 128
labelings at a time, keeping the earliest minimizer. It estimates a 2 GiB
workspace for the broadcast and reduction to choose up to 500 trees per
batch. The estimate excludes the Cartesian label table and resident trees.
The constrained Triton path retains its eight-class limit.

For unconstrained multiclass histogram scoring, HODT carries the best
completed tree's error across SODT blocks and candidate generation stages.
The raw reachability histogram gives a lower bound from samples fixed to
a single leaf and samples with no reachable leaf. When this bound reaches
the incumbent, the scorer skips the subset transform and label search.
The existing block and label tie order is preserved.

`HODT(..., time_limit=30)` sets a soft budget in seconds. By default the
search has no time limit. It checks the clock at stage and batch boundaries.
Ongoing GPU work, compilation and final tree reconstruction can extend past
the deadline. On expiration HODT decodes the best completed candidate or
returns `(None, len(X))` when none was found. A timed search may be partial.
`HODT_restart` passes the remaining budget to each search and records
`time_limit` when the total budget is exhausted.

With `N_min`, trees whose fixed samples already fill every leaf can use
unconstrained scoring. Triton enumerates up to 4,096 reachable assignments
of at most 12 movable samples. Larger problems use dynamic programming
over the remaining leaf quotas. The warp kernel supports up to 256 quota
states and 64 leaf labelings. The exact PyTorch fallback and final route
recovery use only the outstanding quotas. Their state count is the product
of (remaining quota + 1) over leaves, which can still grow with tree size.

## Running the example and CUDA tests

Run the example from the workspace root with the repository virtualenv.
Both search entry points check the CUDA and Triton environment at startup
and raise `RuntimeError` if it is unavailable. Individual operations can
still use PyTorch when their Triton kernels do not support an input.
Triton uses a C compiler and the active Python interpreter's headers.
If the headers are outside the standard include directories, provide them
through `CPATH`. This workspace can use the bundled Python 3.12 headers.

```bash
headers="$PWD/cuPDLPx/local-python-dev/usr/include"
export CPATH="$headers/python3.12:$headers${CPATH:+:$CPATH}"
/home/eren/cuda/torch/venv-torch/bin/python ODT/OHSDT/ohsdt_triton_v3/run_hodt.py
PYTHONPATH="$PWD/ODT/OHSDT" /home/eren/cuda/torch/venv-torch/bin/python \
  -m unittest discover -s ODT/OHSDT/ohsdt_triton_v3/tests -v
```
