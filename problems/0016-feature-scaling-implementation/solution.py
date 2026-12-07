import torch

def feature_scaling(data) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Standardize and Min-Max normalize input data using PyTorch.
    Input: Tensor or convertible of shape (m,n).
    Returns (standardized_data, normalized_data), both rounded to 4 decimals.
    """
    data_t = torch.as_tensor(data, dtype=torch.float)
    n_rows, n_cols = data_t.shape

    standardized_data = torch.empty_like(data_t)
    normalized_data   = torch.empty_like(data_t)

    for j in range(n_cols):                     
        col = data_t[:, j]
        standardized_data[:, j] = (col - col.mean()) / col.std(unbiased=False)
        normalized_data[:, j]   = (col - col.min())  / (col.max() - col.min())

    return (torch.round(standardized_data, decimals=4),
            torch.round(normalized_data,   decimals=4))


