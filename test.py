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
