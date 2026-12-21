# Optimal Hypersurface Decision Trees v3

Import `HODT` and `Tree` from `ohsdt_triton_v3`. HODT selects leaf
labels by minimizing the exact reachable-leaf error, then perturbs the
winning splits to realize the selected routes. With `N_min`, every leaf
must receive strictly more than `N_min` samples.

The CUDA path scores unconstrained two-split trees directly from rule
pairs. For general K it combines reachability and histogram accumulation.
Candidate generation enumerates only combinations of the required size,
preserving rule ranks, ancestry filtering, depth limits and early stopping.

With `N_min`, trees whose fixed samples already fill every leaf can use
unconstrained scoring. Triton enumerates up to 4,096 reachable assignments
of at most 12 movable samples. Larger problems use dynamic programming
over the remaining leaf quotas. The warp kernel supports up to 256 quota
states and 64 leaf labelings. The exact PyTorch fallback and final route
recovery use only the outstanding quotas. Their state count is the product
of (remaining quota + 1) over leaves, which can still grow with tree size.

Run the example from the workspace root with the repository virtualenv.
Triton uses a C compiler and the active Python interpreter's headers.
If the headers are outside the standard include directories, provide them
through `CPATH`. This workspace can use the bundled Python 3.12 headers.

```bash
headers="$PWD/cuPDLPx/local-python-dev/usr/include"
CPATH="$headers/python3.12:$headers${CPATH:+:$CPATH}" \
  /home/eren/cuda/torch/venv-torch/bin/python ODT/OHSDT/ohsdt_triton_v3/run_hodt.py
```
