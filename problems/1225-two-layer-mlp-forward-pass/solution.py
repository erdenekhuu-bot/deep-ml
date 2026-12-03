import torch
import torch.nn as nn


def two_layer_mlp_forward(x, w1, b1, w2, b2):
    """Build a 2-layer MLP, set fixed weights, return scalar output.

    Args:
        x (torch.Tensor): Input of shape (1, 2).
        w1 (torch.Tensor): First Linear weight, shape (2, 2).
        b1 (torch.Tensor): First Linear bias, shape (2,).
        w2 (torch.Tensor): Second Linear weight, shape (1, 2).
        b2 (torch.Tensor): Second Linear bias, shape (1,).

    Returns:
        float: Scalar network output.
    """
    x = torch.tensor(x, dtype=torch.float32)
    w1 = torch.tensor(w1, dtype=torch.float32)
    b1 = torch.tensor(b1, dtype=torch.float32)
    w2 = torch.tensor(w2, dtype=torch.float32)
    b2 = torch.tensor(b2, dtype=torch.float32)

    hidden_dim, in_dim = w1.shape
    out_dim, _ = w2.shape

    model = nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, out_dim),
    )
    with torch.no_grad():
        model[0].weight.copy_(w1)
        model[0].bias.copy_(b1)
        model[2].weight.copy_(w2)
        model[2].bias.copy_(b2)
        result = model(x)
    return result.item()
    
