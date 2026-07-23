#!/usr/bin/env python3
"""
Test whether random action-class ordering affects segmentation results.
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

def run_asot_with_seed(similarity_matrix, seed, config):
    T, N = similarity_matrix.shape
    cost = 1.0 - similarity_matrix

    # Different random seed for each run
    rng = np.random.RandomState(seed)
    perm = rng.permutation(N)
    cost = cost[:, perm]

    cost_tensor = torch.tensor(cost, dtype=torch.float32).unsqueeze(0)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cost_tensor = cost_tensor.to(device)

    # Fixed rho=1.0
    rho = 1.0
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
    seeds = [0, 1, 2, 3, 4]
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

    # Run with different seeds
    print(f"\n=== SEED SWEEP (rho=1.0) ===")
    results = []

    for seed in seeds:
        preds = run_asot_with_seed(similarity_matrix, seed, config)
        n_segments = count_segments(preds)

        # Count unique classes used
        unique_classes = len(set(preds))

        # Check coherence: avg block size
        avg_block_size = len(preds) / n_segments if n_segments > 0 else 0

        results.append({
            'seed': seed,
            'segments': n_segments,
            'unique_classes': unique_classes,
            'avg_block_size': avg_block_size
        })

        print(f"\n--- seed={seed} ---")
        print(f"Predicted segments: {n_segments}")
        print(f"Unique classes used: {unique_classes}")
        print(f"Average block size: {avg_block_size:.1f}")

        # Show first 30 labels
        print(f"First 30 labels: {preds[:30].tolist()}")

    # Summary stats
    segment_counts = [r['segments'] for r in results]
    print(f"\n=== SUMMARY ===")
    print(f"Segment counts: {segment_counts}")
    print(f"Min: {min(segment_counts)}, Max: {max(segment_counts)}, Range: {max(segment_counts) - min(segment_counts)}")

    unique_counts = [r['unique_classes'] for r in results]
    print(f"Unique classes: {unique_counts}")

    print(f"\n=== DONE ===")

if __name__ == "__main__":
    main()