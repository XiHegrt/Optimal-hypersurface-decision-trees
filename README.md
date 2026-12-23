# Optimal Hypersurface Decision Trees (OHSDT)

This repository accompanies the paper [*Optimal Hypersurface Decision Trees*](https://arxiv.org/pdf/2509.12057), see also the [interactive blog for the paper](https://xihegrt.github.io/odt/odt.html). It provides GPU implementations for constructing size-constrained classification trees with hyperplane or polynomial hypersurface splits.

Given a training set and a fixed number of internal nodes, `K`, the solver minimizes the number of misclassified training samples (0–1 loss). It uses polynomial feature lifting, batched enumeration of split configurations, safe geometric pruning based on ancestry relations, and vectorized tree construction.

## Implementations

| Package | Description |
| --- | --- |
| [`ohsdt_torch`](ohsdt_torch/) | Vectorized PyTorch implementation. |
| [`ohsdt_triton`](ohsdt_triton/) | PyTorch with optimized Triton kernels, automatic batch sizing, direct construction, candidate-pool selection, time limits and random restarts. |

Both implementations expose `HODT` for training and `Tree` for inference.

## Installation and running

From the repository root, activate your Python 3.12 environment and run the commands for your chosen implementation. For GPU execution, use Linux, an NVIDIA GPU and a compatible driver. The GPU requirements files include CUDA 12.4 PyTorch.

### PyTorch

```bash
python -m pip install -r ohsdt_torch/requirements.txt
python -m ohsdt_torch.run_hodt
```

### Triton

```bash
python -m pip install -r ohsdt_triton/requirements.txt
python -m ohsdt_triton.run_hodt
```

Triton requires a GPU with compute capability 7.5 or higher, a C compiler and matching Python development headers. If the compiler or headers are missing on Ubuntu with Python 3.12, install them once.

```bash
sudo apt install build-essential python3.12-dev
```

To create a new virtual environment, run `python3.12 -m venv .venv-torch` or `python3.12 -m venv .venv-triton`, then activate it with `source .venv-torch/bin/activate` or `source .venv-triton/bin/activate` before installing. Use `deactivate` before switching environments.

### CPU execution

The PyTorch implementation also supports CPU execution. On a CPU-only machine, install the CPU build of PyTorch using the following requirements file.

```bash
python -m pip install -r ohsdt_torch/requirements-cpu.txt
python -m ohsdt_torch.run_hodt --device cpu
```

If CUDA-enabled PyTorch is already installed, you can directly run the second command. To use your own dataset, add `--dataset examples/toy.csv` or replace that path with your CSV file. When calling the solver in Python, import `HODT` from `ohsdt_torch`, create the input tensors on CPU and pass `device="cpu"` to `HODT`. The Triton implementation requires CUDA.

## Check CUDA and Python headers

For GPU execution, run the environment checker for your implementation.

```bash
python check_env.py torch
python check_env.py triton
```

The script reports the installed Python packages, CUDA availability and GPU name. For Triton, it also checks the GPU compute capability, C compiler, Python headers and Triton CUDA backend. Failed checks include information about the missing prerequisites. If your Python development headers are installed in a custom directory, set `CPATH` to their include paths and rerun the checker.

```bash
export CPATH="/path/to/include/python3.12:/path/to/include${CPATH:+:$CPATH}"
python check_env.py triton
```

## Using a CSV dataset

The included [toy.csv](examples/toy.csv) illustrates the expected format, with two numeric features and a class label in the last column.

```csv
-0.8,-0.3,0
-0.5,0.4,0
-0.2,-0.9,1
0.2,0.8,1
0.6,-0.4,0
0.9,0.6,1
```

Run either implementation with the sample CSV.

```bash
python -m ohsdt_torch.run_hodt --dataset examples/toy.csv
python -m ohsdt_triton.run_hodt --dataset examples/toy.csv
```

For your own dataset, replace the CSV path. Each row must contain numeric features followed by an integer class label (`0, 1, ..., C-1`). Save the file without a header. You can also set `dataset_path` directly in the corresponding `run_hodt.py` and edit the other settings there.

The example loaders remove duplicate feature rows, scale features to approximately `[-1, 1]`, and add reproducible small Gaussian perturbations (`1e-8` in PyTorch and `1e-4` in Triton). The perturbations help avoid degenerate split definitions. Direct calls to `HODT` use the supplied data without this preprocessing.

## Train and predict in Python

The following example uses Triton. For the PyTorch implementation, change the import to `from ohsdt_torch import HODT`.

```python
import torch
from ohsdt_triton import HODT

device = "cuda"
X = torch.tensor(
    [[-0.8, -0.3], [-0.5, 0.4], [-0.2, -0.9],
     [0.2, 0.8], [0.6, -0.4], [0.9, 0.6]],
    dtype=torch.float64, device=device,
)
y = torch.tensor([0, 0, 1, 1, 0, 1], dtype=torch.long, device=device)

degree = 1
result = HODT(
    range(len(X)), X, y,
    K=2, max_depth=3, N_min=None,
    poly_degree=degree, device=device, verbose=True,
)
tree, objective = result[:2]

if tree is not None:
    tree.print_tree()
    predictions = tree.tree_pred(X, poly_degree=degree)
    accuracy = (predictions == y.cpu()).double().mean().item()
    print("Training errors:", int(objective))
    print("Training accuracy:", accuracy)
    print("Tree depth:", tree.max_depth())
```

`X` has shape `(N, D)` and `y` has shape `(N,)`. Use floating-point features (preferably `torch.float64`) and non-negative integer labels starting at zero. `HODT` performs the polynomial feature embedding internally. Apply the same feature preprocessing and `poly_degree` to any test data passed to `tree.tree_pred(X_test, poly_degree)`. Predictions are returned as a CPU `torch.int64` tensor.

The first two return values are the fitted tree and its training misclassification count. A `None` tree indicates that no feasible solution was returned. PyTorch v2 may also return a third value when there are too few defining samples.

### Common parameters

| Parameter | Meaning |
| --- | --- |
| `inds` | Ordered, distinct sample indices used for generating candidate rules. Use `range(len(X))` for the full dataset. |
| `K` | Exact number of splitting rules (internal nodes), giving `K + 1` leaves. |
| `max_depth` | Maximum internal-node depth, with the root at depth zero. `None` uses `K`. `Tree.max_depth()` reports the maximum leaf depth. |
| `N_min` | Each leaf must contain strictly more than `N_min` training samples. `None` disables the constraint. `N_min=0` requires nonempty leaves. |
| `poly_degree` | `1` for hyperplanes, `2` for quadratic hypersurfaces, higher positive integers for higher-degree polynomial splits. `-1` includes linear and squared features without cross terms. |
| `device` | Execution device, default `"cuda"`. PyTorch also supports `"cpu"`. |
| `verbose` | Print search progress. |
| `block_size_ncs` | Batch size for generating nested combinations of rules. |
| `block_size_sodt_vec` | Sequence of batch sizes for scoring tree configurations. |

Triton chooses both batch sizes automatically when they are `None` (the default). PyTorch v2 uses fixed defaults and accepts `earlystop` to limit the number of rule-generation stages.

There are several triton search options that can reduce the search cost or allow a time limit. See [Triton search options](ohsdt_triton/README.md#triton-search-options) for details.
