#!/usr/bin/env python3
"""
Extended rho sweep for Breakfast - higher rho values to find convergence.
"""

import torch
import numpy as np
from ovtas.datasets.breakfast import BreakfastDataset
from ovtas.faes.extract import extract_text_embeddings, extract_frame_embeddings
from ovtas.faes.vlm_models import get_vlm_model
from ovtas.legacy_asot.asot import segment_asot, temporal_prior

def count_segments(label_sequence):
    if len(label_sequence) == 0:
        return 0
    segments = 1
    for i in range(1, len(label_sequence)):
        if label_sequence[i] != label_sequence[i-1]:
            segments += 1
    return segments

def run_asot_with_rho(similarity_matrix, rho, config):
    T, N = similarity_matrix.shape
    cost = 1.0 - similarity_matrix
    rng = np.random.RandomState(42)
    perm = rng.permutation(N)
    cost = cost[:, perm]

    cost_tensor = torch.tensor(cost, dtype=torch.float32).unsqueeze(0)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cost_tensor = cost_tensor.to(device)

    temp_prior_tensor = temporal_prior(T, N, rho, device)
    cost_tensor = cost_tensor + temp_prior_tensor.unsqueeze(0)

    mask = torch.ones((1, T), dtype=torch.bool, device=device)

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

    preds_permuted = segmentation.argmax(dim=2).squeeze(0).cpu().numpy()
    preds = np.array([perm[p] for p in preds_permuted])

    return preds

def main():
    class OVTASConfig:
        eps = 0.07
        alpha = 0.5
        radius = 0.04
        ub_frames = False
        ub_actions = False
        lambda_frames = 0.11
        lambda_actions = 0.01

    config = OVTASConfig()
    rho_values = [0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
    target_video = "P03_cam01_P03_cereals"

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")

    print(f"Loading VLM...")
    vlm = get_vlm_model("siglip", "google/siglip-base-patch16-224", device)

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

    print(f"\n=== TARGET VIDEO: {target_video} ===")
    frames, gt_tensor, video_name = dataset[target_idx]
    print(f"Frames: {len(frames)}, GT segments: {count_segments(gt_tensor.numpy())}")

    print(f"\nExtracting embeddings...")
    text_embeddings = extract_text_embeddings(vlm, action_labels, dataset_name="breakfast")
    image_embeddings = extract_frame_embeddings(vlm, frames, batch_size=8)

    similarity_matrix = (image_embeddings @ text_embeddings.T).cpu().numpy()
    print(f"Similarity matrix shape: {similarity_matrix.shape}")

    # Cost matrix stats
    cost_matrix = 1.0 - similarity_matrix
    print(f"\n--- Cost Matrix Stats ---")
    print(f"Std: {cost_matrix.std():.4f}")

    T, N = similarity_matrix.shape

    # Temporal prior scale check
    print(f"\n--- Temporal Prior Scale (T={T}, N={N}) ---")
    for rho in rho_values:
        tp = temporal_prior(T, N, rho, torch.device("cpu")).numpy()
        print(f"rho={rho}: prior std={tp.std():.4f}, range=[{tp.min():.4f}, {tp.max():.4f}]")

    # Extended rho sweep
    print(f"\n=== EXTENDED RHO SWEEP ===")
    best_rho = None
    best_diff = float('inf')

    for rho in rho_values:
        preds = run_asot_with_rho(similarity_matrix, rho, config)

        n_segments = count_segments(preds)
        diff = abs(n_segments - 6)  # GT is 6

        if diff < best_diff:
            best_diff = diff
            best_rho = rho

        print(f"\n--- rho={rho} ---")
        print(f"Predicted segments: {n_segments}, diff from GT=6: {diff}")

    # Show detailed output for best rho
    print(f"\n=== DETAILED VIEW: rho={best_rho} (closest to GT=6) ===")
    preds_best = run_asot_with_rho(similarity_matrix, best_rho, config)

    print(f"Predicted segments: {count_segments(preds_best)}")
    print(f"\nFirst 100 labels:")
    print(preds_best[:100].tolist())

    # Show contiguous blocks
    print(f"\nContiguous blocks (start_idx, end_idx, class):")
    start = 0
    for i in range(1, len(preds_best)):
        if preds_best[i] != preds_best[i-1]:
            print(f"  [{start}, {i}): class {preds_best[start]}")
            start = i
    print(f"  [{start}, {len(preds_best)}): class {preds_best[start]}")

    # Also try a few intermediate values around best
    print(f"\n=== FINE-GRAINED SEARCH around rho={best_rho} ===")
    fine_rhos = [best_rho - 0.3, best_rho - 0.2, best_rho - 0.1, best_rho + 0.1, best_rho + 0.2, best_rho + 0.3]
    for rho in fine_rhos:
        if rho <= 0:
            continue
        preds = run_asot_with_rho(similarity_matrix, rho, config)
        n_segments = count_segments(preds)
        print(f"rho={rho:.1f}: segments={n_segments}")

    print(f"\n=== DONE ===")

if __name__ == "__main__":
    main()