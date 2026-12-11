import torch

def softmax(t, dim):
    """Numerically stable softmax along dim.

    Args:
        t (torch.Tensor): input tensor
        dim (int): dimension along which to apply softmax

    Returns:
        torch.Tensor: tensor of same shape as t; slices along dim sum to 1
    """
    """
        THAT'S I THOUGHT BUT MORE BETTER BELOW THERE !!!

        t=torch.tensor(t,dtype=torch.float32)
        row,col=t.shape
        result=torch.empty_like(t)

        if dim==0:
            for i in range(col): 
                max_t=t[:,i].max()
                exp_t = torch.exp(t[:, i] - max_t)
                result[:, i] = exp_t / torch.sum(exp_t)
        else:
            for i in range(row):
                max_t=t[i,:].max()
                exp_t = torch.exp(t[i, :] - max_t)
                result[i, :] = exp_t / torch.sum(exp_t)
        return result
     """
    max_t = t.max(dim=dim, keepdim=True).values
    exp_t = torch.exp(t - max_t)
    return exp_t / exp_t.sum(dim=dim, keepdim=True)
    
