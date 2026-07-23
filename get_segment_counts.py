#!/usr/bin/env python3
"""
Script to compute predicted vs ground truth segment counts for Breakfast dataset videos.
"""

import os
import sys
import torch
import numpy as np
from tqdm import tqdm

# Add project root to path
sys.path.append('/Users/sagnikchandra/Documents/Thesis/action_seg_ot')

from ovtas.datasets.breakfast import BreakfastDataset
from ovtas.faes.extract import extract_text_embeddings, extract_frame_embeddings
from ovtas.faes.vlm_models import get_vlm_model
from ovtas.smts.wrapper import run_smts_decoder

def count_segments(label_sequence):
    """Count the number of segments in a label sequence."""
    if len(label_sequence) == 0:
        return 0
    segments = 1
    for i in range(1, len(label_sequence)):
        if label_sequence[i] != label_sequence[i-1]:
            segments += 1
    return segments

def main():
    print("Computing predicted vs ground truth segment counts for Breakfast dataset...")

    # Configuration
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model_family = "siglip"
    model_id = "google/siglip-base-patch16-224"
    dataset_dir = "data/breakfast"

    print(f"Loading {model_id} on {device}...")
    vlm = get_vlm_model(model_family, model_id, device)

    # Hyperparameters (same as used in evaluation)
    class OVTASConfig:
        rho = 0.1             # Temporal prior weight
        eps = 0.07            # Entropy regularization (from paper)
        alpha = 0.5           # FGW interpolation (from paper)
        radius = 0.04         # Local structural prior radius (from paper)
        ub_frames = False     # Balanced OT
        ub_actions = False
        lambda_frames = 0.11  # (only active if unbalanced)
        lambda_actions = 0.01 # (only active if unbalanced)

    config = OVTASConfig()

    # Load dataset
    print("\nLoading Breakfast dataset...")
    dataset = BreakfastDataset(root_dir=dataset_dir, split="split1", fps_align=True)
    action_labels = dataset._get_action_labels()
    print(f"Dataset loaded: {len(dataset)} videos, {len(action_labels)} action classes")

    # Process each video
    print("\nComputing predictions and segment counts...")
    results = []

    for i in tqdm(range(len(dataset)), desc="Processing videos"):
        frames, gt_tensor, video_name = dataset[i]

        # Feature Extraction (FAES)
        text_embeddings = extract_text_embeddings(vlm, action_labels, dataset_name="breakfast")
        image_embeddings = extract_frame_embeddings(vlm, frames, batch_size=8)

        # Similarity Matrix and Optimal Transport (SMTS)
        similarity_matrix = (image_embeddings @ text_embeddings.T).cpu().numpy()
        preds_np = run_smts_decoder(similarity_matrix, config)

        # Ground truth and predictions as numpy arrays
        gt_np = gt_tensor.numpy()

        # Count segments
        gt_segments = count_segments(gt_np)
        pred_segments = count_segments(pred_np)

        # Store results
        results.append({
            'video_name': video_name,
            'gt_segments': gt_segments,
            'pred_segments': pred_segments,
            'gt_length': len(gt_np),
            'pred_length': len(pred_np),
            'diff': pred_segments - gt_segments
        })

    # Print results table
    print("\n" + "="*80)
    print("PREDICTED vs GROUND TRUTH SEGMENT COUNTS")
    print("="*80)
    print(f"{'Video':<25} {'GT Seg':<10} {'Pred Seg':<10} {'Diff':<8} {'GT Len':<10} {'Pred Len':<10}")
    print("-"*80)

    total_gt_segments = 0
    total_pred_segments = 0
    total_diff = 0

    for result in results:
        print(f"{result['video_name']:<25} {result['gt_segments']:<10} {result['pred_segments']:<10} "
              f"{result['diff']:<8} {result['gt_length']:<10} {result['pred_length']:<10}")

        total_gt_segments += result['gt_segments']
        total_pred_segments += result['pred_segments']
        total_diff += result['diff']

    print("-"*80)
    print(f"{'TOTAL':<25} {total_gt_segments:<10} {total_pred_segments:<10} {total_diff:<8}")
    print(f"{'MEAN PER VIDEO':<25} {total_gt_segments/len(results):<10.2f} {total_pred_segments/len(results):<10.2f} {total_diff/len(results):<8.2f}")

    # Save results to file
    import json
    from datetime import datetime

    results_dir = "ovtas/results"
    os.makedirs(results_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    results_data = {
        'timestamp': datetime.now().isoformat(),
        'dataset': 'Breakfast',
        'split': 'split1',
        'model': model_id,
        'device': device,
        'hyperparameters': {
            'rho': config.rho,
            'eps': config.eps,
            'alpha': config.alpha,
            'radius': config.radius,
            'ub_frames': config.ub_frames,
            'ub_actions': config.ub_actions,
            'lambda_frames': config.lambda_frames,
            'lambda_actions': config.lambda_actions
        },
        'per_video_results': [
            {
                'video_name': r['video_name'],
                'gt_segments': r['gt_segments'],
                'pred_segments': r['pred_segments'],
                'difference': r['diff'],
                'ground_truth_length': r['gt_length'],
                'prediction_length': r['pred_length']
            }
            for r in results
        ],
        'summary': {
            'total_videos': len(results),
            'total_gt_segments': total_gt_segments,
            'total_pred_segments': total_pred_segments,
            'mean_gt_segments_per_video': total_gt_segments / len(results),
            'mean_pred_segments_per_video': total_pred_segments / len(results),
            'mean_difference_per_video': total_diff / len(results)
        }
    }

    output_file = os.path.join(results_dir, f'segment_counts_{timestamp}.json')
    with open(output_file, 'w') as f:
        json.dump(results_data, f, indent=2)

    print(f"\nResults saved to: {output_file}")

    # Also create a simple text file with just the table for easy viewing
    txt_file = os.path.join(results_dir, f'segment_counts_{timestamp}.txt')
    with open(txt_file, 'w') as f:
        f.write("PREDICTED vs GROUND TRUTH SEGMENT COUNTS\n")
        f.write("="*50 + "\n")
        f.write(f"{'Video':<25} {'GT Seg':<10} {'Pred Seg':<10} {'Diff':<8}\n")
        f.write("-"*50 + "\n")
        for result in results:
            f.write(f"{result['video_name']:<25} {result['gt_segments']:<10} {result['pred_segments']:<10} {result['diff']:<8}\n")
        f.write("-"*50 + "\n")
        f.write(f"{'TOTAL':<25} {total_gt_segments:<10} {total_pred_segments:<10} {total_diff:<8}\n")
        f.write(f"{'MEAN':<25} {total_gt_segments/len(results):<10.2f} {total_pred_segments/len(results):<10.2f} {total_diff/len(results):<8.2f}\n")

    print(f"Summary saved to: {txt_file}")

if __name__ == "__main__":
    main()