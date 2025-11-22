"""
Metrics utilities
"""
import torch


def compute_perplexity(loss: torch.Tensor) -> torch.Tensor:
    """
    Compute perplexity from cross-entropy loss.
    
    Args:
        loss: Cross-entropy loss (scalar or tensor)
    
    Returns:
        perplexity: Perplexity (exp(loss))
    """
    return torch.exp(loss)

