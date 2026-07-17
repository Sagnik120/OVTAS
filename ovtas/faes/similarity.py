import torch

def compute_similarity_matrix(frame_embeddings: torch.Tensor, action_embeddings: torch.Tensor) -> torch.Tensor:
    """
    Computes the Cosine similarity matrix S = X @ A.T
    Args:
        frame_embeddings: X (T x C) L2-normalized
        action_embeddings: A (N x C) L2-normalized
    Returns:
        S: (T x N) similarity matrix with values in [-1, 1]
    """
    return frame_embeddings @ action_embeddings.T

def compute_cost_matrix(similarity_matrix: torch.Tensor) -> torch.Tensor:
    """
    Converts similarity matrix to cost matrix C = 1 - S
    """
    return 1.0 - similarity_matrix
