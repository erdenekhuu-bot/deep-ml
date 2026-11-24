import torch
import torch.nn as nn


def single_neuron_forward(x):
    """Forward pass of one fixed linear neuron.

    Args:
        x: torch.Tensor of shape (1, 3).

    Returns:
        Python float, the neuron output.
    """
    # TODO: build nn.Linear(3, 1), set fixed weight/bias under no_grad, return float output
    import torch
import torch.nn as nn


def single_neuron_forward(x: torch.Tensor) -> float:
    """Forward pass of one fixed linear neuron.

    Args:
        x: torch.Tensor of shape (1, 3).

    Returns:
        Python float, the neuron output.
    """
    layer = nn.Linear(3, 1)
    with torch.no_grad():
        layer.weight.copy_(
            torch.tensor(
                [[0.5, -0.2, 0.3]],
                dtype=layer.weight.dtype,
                device=layer.weight.device,
            )
        )
        layer.bias.copy_(
            torch.tensor(
                [0.1],
                dtype=layer.bias.dtype,
                device=layer.bias.device,
            )
        )

    x_input = x.to(dtype=layer.weight.dtype, device=layer.weight.device)
    output = layer(x_input)
    return float(output.item())
