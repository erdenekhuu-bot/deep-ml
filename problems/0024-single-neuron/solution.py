import torch
import torch.nn.functional as F

def single_neuron_model(features: list[list[float]], labels: list[int], weights: list[float], bias: float) -> tuple[list[float], float]:
    """
    Simulates a single neuron with sigmoid activation for binary classification.
    
    Args:
        features: List of feature vectors (each a list of floats)
        labels: List of true binary labels
        weights: Neuron weights (one per feature)
        bias: Neuron bias term
    
    Returns:
        Tuple of (predicted probabilities rounded to 4 decimal places, MSE rounded to 4 decimal places)
    """
    features=torch.tensor(features,dtype=torch.float32)
    weights=torch.tensor(weights,dtype=torch.float32)
    labels=torch.tensor(labels,dtype=torch.float32)
    bias=torch.tensor(bias,dtype=torch.float32)
    # Your code here using PyTorch built-ins:
    # - torch.matmul() for linear combination
    # - torch.sigmoid() for activation
    # - torch.nn.functional.mse_loss() for MSE
    transform=torch.matmul(features,weights)+bias
    probability=torch.sigmoid(transform)
    loss=F.mse_loss(probability,labels)
    return (probability.tolist(),loss.item())