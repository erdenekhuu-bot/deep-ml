import torch
import torch.nn.functional as F

def train_neuron(features: torch.Tensor, labels: torch.Tensor, initial_weights: torch.Tensor, initial_bias: float, learning_rate: float, epochs: int) -> tuple[list[float], float, list[float]]:
    """
    Simulates a single neuron with sigmoid activation and trains it using
    backpropagation with MSE loss via SGD.

    Args:
        features: Input feature tensor of shape (n_samples, n_features)
        labels: Binary label tensor of shape (n_samples,)
        initial_weights: Initial weight tensor of shape (n_features,)
        initial_bias: Initial bias scalar
        learning_rate: Learning rate for SGD
        epochs: Number of training epochs

    Returns:
        Tuple of (updated_weights, updated_bias, mse_values) all rounded to 4 decimal places
    """
    features = torch.tensor(features, dtype=torch.float64)
    labels = torch.tensor(labels, dtype=torch.float64).reshape(-1)
    weights = torch.tensor(initial_weights, dtype=torch.float64)
    bias = float(initial_bias)

    n = features.shape[0]
    mse_values = []

    for _ in range(epochs):
        forward = torch.matmul(features, weights) + bias # wx+b
        pred = torch.sigmoid(forward)
        loss = (1 / n) * torch.sum((pred - labels) ** 2) # mse loss
        mse_values.append(round(loss.item(), 4))
        mse_grad = (2 / n) * (pred - labels) # derivative by mse
        sigmoid_grad = pred * (1 - pred) # derivative by sigmoid
        chain_rule = mse_grad * sigmoid_grad # multiply all local derivatives
        grad_w = torch.matmul(features.T, chain_rule) # update weight
        grad_b = torch.sum(chain_rule) # update bias
        weights = weights - learning_rate * grad_w # gradient descent
        bias = bias - learning_rate * grad_b.item()

    return (
        [round(w, 4) for w in weights.tolist()],
        round(bias, 4),
        mse_values
    )
