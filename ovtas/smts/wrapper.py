import torch
import numpy as np

# Import from legacy ASOT codebase
from ovtas.legacy_asot.asot import segment_asot, temporal_prior

def run_smts_decoder(similarity_matrix: np.ndarray, config) -> np.ndarray:
    """
    Runs the SMTS stage (Optimal Transport Decoder) using the ASOT implementation.
    Args:
        similarity_matrix: (T, N) ndarray in [-1, 1]
        config: the SMTS config object
    Returns:
        preds: (T,) array of predicted class indices
    """
    T, N = similarity_matrix.shape
    
    # Cost matrix C = 1 - S
    cost = 1.0 - similarity_matrix
    
    # OVTAS paper: "only the set of actions is known, and their order is randomized when constructing the temporal prior R"
    # To implement this, we randomly permute the columns of the cost matrix before feeding to ASOT.
    rng = np.random.RandomState(42)  # Fixed seed for reproducibility
    perm = rng.permutation(N)
    cost = cost[:, perm]
    
    # Convert to torch tensor with shape (1, T, N) for batched ASOT solver
    cost_tensor = torch.tensor(cost, dtype=torch.float32).unsqueeze(0)
    
    # Device setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cost_tensor = cost_tensor.to(device)
    
    # Temporal Prior R
    rho = getattr(config, 'rho', None)
    if rho is None:
        raise ValueError("SMTS Config requires a 'rho' parameter specifying the temporal prior weight.")
    temp_prior_tensor = temporal_prior(T, N, rho, device)
    
    # Add temporal prior to cost
    cost_tensor = cost_tensor + temp_prior_tensor.unsqueeze(0)
    
    # Mask
    mask = torch.ones((1, T), dtype=torch.bool, device=device)
    
    # Run ASOT solver
    # Balanced OT configuration (ub_frames=False, ub_actions=False) as default OVTAS
    segmentation, _ = segment_asot(
        cost_tensor,
        mask=mask,
        eps=config.eps,
        alpha=config.alpha,
        radius=config.radius,
        ub_frames=config.ub_frames,
        ub_actions=config.ub_actions,
        lambda_frames=config.lambda_frames,
        lambda_actions=config.lambda_actions,
        n_iters=(25, 1) # Default ASOT iterations
    )
    
    # Predict by argmax
    preds_permuted = segmentation.argmax(dim=2).squeeze(0).cpu().numpy()
    
    # Map back to original action ordering
    preds = np.array([perm[p] for p in preds_permuted])
    
    return preds
