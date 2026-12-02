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
    n=features.shape[0]
    mse_values=[]
    for _ in range(epochs):
        z=torch.matmul(features,initial_weights)+initial_bias
        y_hat=torch.sigmoid(z)
        mse=(1/n)*torch.sum((y_hat-labels)**2)
        mse_values.append(round(mse.item(),4))
        d_yhat=(2/n)*(y_hat-labels)
        d_z=d_yhat*y_hat*(1-y_hat)
        grad_w=features.T @ d_z
        grad_b=d_z.sum()
        initial_weights=initial_weights-learning_rate*grad_w
        initial_bias=initial_bias-learning_rate*grad_b.item()
    
    return ([round(v, 4) for v in initial_weights.tolist()],round(initial_bias, 4),mse_values)
