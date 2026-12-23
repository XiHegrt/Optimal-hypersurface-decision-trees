import argparse
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch


def load_dataset(path, device, *, noise_std=1e-4):
    """Normalize the CSV features and add reproducible noise before embedding."""
    data = np.loadtxt(path, delimiter=",")
    X, rows = np.unique(data[:, :-1], axis=0, return_index=True)
    y = data[rows, -1].astype(int)
    y[y == -1] = 0
    minima, maxima = X.min(axis=0), X.max(axis=0)
    X = 2 * (X - minima) / (maxima - minima + 1e-8) - 1
    # Perturb the samples into general position for fitting the split rules.
    X += np.random.RandomState(2024).normal(0, noise_std, size=X.shape)
    return torch.as_tensor(X, dtype=torch.float64, device=device), torch.as_tensor(y, device=device)


if __name__ == "__main__":
    if __package__:
        from . import HODT
    else:
        # A direct editor launch puts the script's directory on the import path.
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from ohsdt_triton import HODT

    dataset_path = None  # Set to a CSV path to use its last column as labels.
    parser = argparse.ArgumentParser(description="Run the Triton OHSDT example.")
    parser.add_argument("--dataset", default=dataset_path, help="Path to a headerless CSV.")
    dataset_path = parser.parse_args().dataset
    device = "cuda"
    K = 2
    max_depth = 3
    N_min = None
    poly_degree = 1
    candidate_prefix = 50
    verbose = True

    if dataset_path is None:
        X = torch.tensor(
            [[-0.8, -0.3], [-0.5, 0.4], [-0.2, -0.9], [0.2, 0.8], [0.6, -0.4], [0.9, 0.6]],
            dtype=torch.float64, device=device,
        )
        y = torch.tensor([0, 0, 1, 1, 0, 1], device=device)
    else:
        X, y = load_dataset(dataset_path, device)

    start = perf_counter()
    result = HODT(
        range(len(X)), X, y, K, max_depth, N_min, poly_degree=poly_degree,
        candidate_prefix=candidate_prefix,
        device=device, verbose=verbose,
    )
    tree, objective = result[:2]
    print(f"Time taken: {perf_counter() - start:.3f} seconds")
    if tree is not None:
        tree.print_tree()
    print(f"Objective: {objective}")
