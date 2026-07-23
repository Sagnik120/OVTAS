#!/usr/bin/env python3
"""
Diagnostic script: single video rho sweep for Breakfast.
Compares behavior across rho values to diagnose over-segmentation.
"""

import torch
import numpy as np
from ovtas.datasets.breakfast import BreakfastDataset
from ovtas.faes.extract import extract_text_embeddings, extract_frame_embeddings
from ovtas.faes.vlm_models import get_vlm_model
from ovtas.legacy_asot.asot import segment_asot, temporal_prior

def count_segments(label_sequence):
    """Count the number of segments in a label sequence."""
    if len(label_sequence) == 0:
        return 0
    segments = 1
    for i in range(1, len(label_sequence)):
        if label_sequence[i] != label_sequence[i-1]:
            segments += 1
    return segments

def run_asot_with_rho(similarity_matrix, rho, config):
    """Run ASOT decoder with specific rho value."""
    T, N = similarity_matrix.shape

    # Cost matrix C = 1 - S
    cost = 1.0 - similarity_matrix

    # Same permutation as wrapper (fixed seed)
    rng = np.random.RandomState(42)
    perm = rng.permutation(N)
    cost = cost[:, perm]

    # Convert to torch
    cost_tensor = torch.tensor(cost, dtype=torch.float32).unsqueeze(0)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cost_tensor = cost_tensor.to(device)

    # Temporal prior
    temp_prior_tensor = temporal_prior(T, N, rho, device)
    cost_tensor = cost_tensor + temp_prior_tensor.unsqueeze(0)

    mask = torch.ones((1, T), dtype=torch.bool, device=device)

    # Run ASOT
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
        n_iters=(25, 1)
    )

    # Predict
    preds_permuted = segmentation.argmax(dim=2).squeeze(0).cpu().numpy()
    preds = np.array([perm[p] for p in preds_permuted])

    return preds, cost, perm

def main():
    # Configuration - paper hyperparameters
    class OVTASConfig:
        eps = 0.07
        alpha = 0.5
        radius = 0.04
        ub_frames = False
        ub_actions = False
        lambda_frames = 0.11
        lambda_actions = 0.01

    config = OVTASConfig()
    rho_values = [0.02, 0.05, 0.1, 0.2, 0.5]

    # Target video
    target_video = "P03_cam01_P03_cereals"

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load VLM
    print(f"Loading VLM...")
    vlm = get_vlm_model("siglip", "google/siglip-base-patch16-224", device)

    # Load dataset
    print(f"Loading Breakfast dataset...")
    dataset = BreakfastDataset(root_dir="data/breakfast", split="split1", fps_align=True)
    action_labels = dataset._get_action_labels()
    print(f"Dataset: {len(dataset)} videos, {len(action_labels)} action classes")

    # Find target video
    target_idx = None
    for i in range(len(dataset)):
        _, _, vn = dataset[i]
        if vn == target_video:
            target_idx = i
            break

    if target_idx is None:
        print(f"ERROR: Could not find video {target_video}")
        return

    print(f"\n=== TARGET VIDEO: {target_video} ===")
    frames, gt_tensor, video_name = dataset[target_idx]
    print(f"Frames: {len(frames)}, GT segments: {count_segments(gt_tensor.numpy())}")

    # Extract embeddings
    print(f"\nExtracting embeddings...")
    text_embeddings = extract_text_embeddings(vlm, action_labels, dataset_name="breakfast")
    image_embeddings = extract_frame_embeddings(vlm, frames, batch_size=8)

    # Compute similarity matrix
    similarity_matrix = (image_embeddings @ text_embeddings.T).cpu().numpy()
    print(f"Similarity matrix shape: {similarity_matrix.shape}")

    # Cost matrix stats
    cost_matrix = 1.0 - similarity_matrix
    print(f"\n--- Cost Matrix Stats ---")
    print(f"Min:  {cost_matrix.min():.4f}")
    print(f"Max:  {cost_matrix.max():.4f}")
    print(f"Mean: {cost_matrix.mean():.4f}")
    print(f"Std:  {cost_matrix.std():.4f}")

    # Temporal prior stats for different rho
    T, N = similarity_matrix.shape
    print(f"\n--- Temporal Prior Stats (T={T}, N={N}) ---")
    for rho in rho_values:
        tp = temporal_prior(T, N, rho, torch.device("cpu")).numpy()
        print(f"rho={rho}: min={tp.min():.4f}, max={tp.max():.4f}, mean={tp.mean():.4f}")

    # Rho sweep
    print(f"\n=== RHO SWEEP ===")
    for rho in rho_values:
        preds, cost, perm = run_asot_with_rho(similarity_matrix, rho, config)

        n_segments = count_segments(preds)
        first_50 = preds[:50]

        # Check for rapid flickering
        changes = sum(1 for i in range(1, len(first_50)) if first_50[i] != first_50[i-1])

        print(f"\n--- rho={rho} ---")
        print(f"Predicted segments: {n_segments}")
        print(f"Changes in first 50: {changes}")
        print(f"First 50 labels: {first_50.tolist()}")

    print(f"\n=== DONE ===")

if __name__ == "__main__":
    main()