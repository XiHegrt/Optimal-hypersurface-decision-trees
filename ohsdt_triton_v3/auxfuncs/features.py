from itertools import combinations_with_replacement

import torch


def embedding(X, poly_degree):
    """Lift features to monomials in the order used by the split weights."""
    if poly_degree == 1:
        return X
    if poly_degree == -1:
        return torch.cat((X, X.square()), dim=1)
    if poly_degree > 1:
        homogeneous = torch.cat((X.new_ones((X.shape[0], 1)), X), dim=1)
        monomials = list(combinations_with_replacement(range(homogeneous.shape[1]), poly_degree))
        indices = torch.tensor(monomials[1:], dtype=torch.long, device=X.device)
        return homogeneous[:, indices].prod(dim=-1)


def fit_w(X, comb):
    """Solve w·x = 1 on the defining samples of one or more splits."""
    points = X[comb]
    return torch.linalg.solve(points, points.new_ones((*points.shape[:-1], 1))).squeeze(-1)
