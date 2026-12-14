import torch

def calculate_perplexity(probabilities: list[float]) -> float:
    """
    Calculate the perplexity of a language model given token probabilities.
    
    Args:
        probabilities: List of probabilities P(token_i | context) for each token
                      in the sequence, where each probability is in (0, 1]
    
    Returns:
        Perplexity value as a float
    """
    x=torch.tensor(probabilities,dtype=torch.float32)
    # pp=torch.exp((-1/x.size()[0]*(torch.sum(torch.log(x)))))
    pp=torch.prod(x)**(-1/x.size()[0]) # product version
    return pp.item()