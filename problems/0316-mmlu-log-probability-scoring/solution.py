import torch

def mmlu_log_prob_score(log_probs: list, correct_answers: list) -> dict:
    """
    Compute MMLU-style log-probability scoring metrics using PyTorch.
    
    Args:
        log_probs: List of lists, where each inner list contains 
                   log-probabilities for each answer choice
        correct_answers: List of correct answer indices (0-indexed)
    
    Returns:
        Dictionary with 'accuracy', 'predictions', and 'avg_correct_prob'
    """
    x=torch.as_tensor(log_probs,dtype=torch.float32)
    prob_x=torch.softmax(x,dim=1)
    pred=torch.argmax(x,dim=1)
    correct = torch.as_tensor(correct_answers, dtype=torch.long)
    N = x.shape[0]
    acc = (pred == correct).float().mean()
    avg_correct_prob = prob_x[torch.arange(N), correct].mean()
    # acc=1/x.size()[0]*(pred.sum())
    # acc_prob=1/x.size()[0]*(prob_x)
    return {
        'accuracy' : acc.item(),
        'predictions': pred.tolist(),
        'avg_correct_prob': avg_correct_prob.item()
    }