import os
import json
import datetime
import torch
import numpy as np
from tqdm import tqdm
from ovtas.datasets.breakfast import BreakfastDataset
from ovtas.faes.extract import extract_text_embeddings, extract_frame_embeddings
from ovtas.faes.vlm_models import get_vlm_model
from ovtas.smts.wrapper import run_smts_decoder
from ovtas.metrics.evaluator import Evaluator

def count_segments(label_sequence):
    """Count the number of segments in a label sequence."""
    if len(label_sequence) == 0:
        return 0
    segments = 1
    for i in range(1, len(label_sequence)):
        if label_sequence[i] != label_sequence[i-1]:
            segments += 1
    return segments

def evaluate_breakfast_detailed():
    """Evaluate Breakfast dataset with per-video segment counts."""
    # Configuration
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model_family = "siglip"
    model_id = "google/siglip-base-patch16-224"
    dataset_dir = "data/breakfast"
    results_dir = "ovtas/results"

    print(f"Loading {model_id} on {device}...")
    vlm = get_vlm_model(model_family, model_id, device)

    # Paper Hyperparameters for Breakfast (OVTAS)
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
    print(f"\n--- Loading Breakfast dataset ---")
    dataset = BreakfastDataset(root_dir=dataset_dir, split="split1", fps_align=True)
    action_labels = dataset._get_action_labels()
    print(f"Dataset loaded: {len(dataset)} videos, {len(action_labels)} action classes")

    # Store results for each video
    video_results = []
    overall_evaluator = Evaluator(thresholds=[0.1, 0.25, 0.5])

    print(f"\n--- Processing videos ---")
    for i in tqdm(range(len(dataset)), desc="Processing videos"):
        frames, gt_tensor, video_name = dataset[i]

        # 1. Feature Extraction (FAES)
        text_embeddings = extract_text_embeddings(vlm, action_labels, dataset_name="breakfast")
        image_embeddings = extract_frame_embeddings(vlm, frames, batch_size=8)

        # 2. Similarity Matrix and Optimal Transport (SMTS)
        similarity_matrix = (image_embeddings @ text_embeddings.T).cpu().numpy()
        preds_np = run_smts_decoder(similarity_matrix, config)

        # 3. Metrics
        gt_np = gt_tensor.numpy()
        pred_str = np.array([action_labels[p] for p in preds_np])
        gt_str   = np.array([action_labels[g] for g in gt_np])

        # Count segments
        gt_segments = count_segments(gt_np)
        pred_segments = count_segments(pred_np)

        # Store video results
        video_results.append({
            'video_name': video_name,
            'gt_segments': gt_segments,
            'pred_segments': pred_segments,
            'gt_length': len(gt_np),
            'pred_length': len(pred_np)
        })

        # Add to overall evaluator
        overall_evaluator.add_prediction(pred_str, gt_str)

    # Print per-video segment counts
    print("\n" + "="*80)
    print("PER-VIDEO SEGMENT COUNTS")
    print("="*80)
    print(f"{'Video':<25} {'GT Segments':<12} {'Pred Segments':<15} {'Difference':<12}")
    print("-"*80)

    total_gt_segments = 0
    total_pred_segments = 0

    for result in video_results:
        video_name = result['video_name']
        gt_seg = result['gt_segments']
        pred_seg = result['pred_segments']
        diff = pred_seg - gt_seg

        print(f"{video_name:<25} {gt_seg:<12} {pred_seg:<15} {diff:<12}")

        total_gt_segments += gt_seg
        total_pred_segments += pred_seg

    print("-"*80)
    print(f"{'TOTAL':<25} {total_gt_segments:<12} {total_pred_segments:<15} {total_pred_segments - total_gt_segments:<12}")
    print(f"{'AVERAGE PER VIDEO':<25} {total_gt_segments/len(video_results):<12.2f} {total_pred_segments/len(video_results):<15.2f} {(total_pred_segments - total_gt_segments)/len(video_results):<12.2f}")

    # Overall metrics
    print("\n" + "="*80)
    print("OVERALL METRICS")
    print("="*80)
    final_metrics = overall_evaluator.get_metrics()
    avg_score = (final_metrics['Accuracy'] + final_metrics['Edit'] +
                 final_metrics['F1@10'] + final_metrics['F1@25'] + final_metrics['F1@50']) / 5.0
    final_metrics["Avg"] = avg_score

    print(f"Acc:   {final_metrics['Accuracy']:.2f}")
    print(f"Edit:  {final_metrics['Edit']:.2f}")
    print(f"F1@10: {final_metrics['F1@10']:.2f}")
    print(f"F1@25: {final_metrics['F1@25']:.2f}")
    print(f"F1@50: {final_metrics['F1@50']:.2f}")
    print(f"Avg:   {avg_score:.2f}")

    # Save results
    def save_results(results_dict: dict, filename: str):
        """Save results as JSON and a human-readable markdown table."""
        os.makedirs(results_dir, exist_ok=True)

        # Save JSON
        json_path = os.path.join(results_dir, filename + ".json")
        with open(json_path, "w") as f:
            json.dump(results_dict, f, indent=2)
        print(f"\n  -> Saved JSON: {json_path}")

        # Save Markdown
        md_path = os.path.join(results_dir, filename + ".md")
        with open(md_path, "w") as f:
            f.write(f"# OVTAS Breakfast Evaluation Results (rho={results_dict['hyperparameters']['rho']})\n\n")
            f.write(f"**Model:** `{results_dict['model']}`  \n")
            f.write(f"**Device:** `{results_dict['device']}`  \n")
            f.write(f"**Date:** `{results_dict['timestamp']}`  \n\n")

            f.write("## Per-Split Results\n\n")
            f.write("| Split | Acc | Edit | F1@10 | F1@25 | F1@50 |\n")
            f.write("|-------|-----|------|-------|-------|-------|\n")
            for s, m in results_dict["splits"].items():
                f.write(f"| {s} | {m['Accuracy']:.2f} | {m['Edit']:.2f} | "
                        f"{m['F1@10']:.2f} | {m['F1@25']:.2f} | {m['F1@50']:.2f} |\n")

            f.write("\n## Overall Average (All Splits)\n\n")
            f.write("| Acc | Edit | F1@10 | F1@25 | F1@50 | **Avg** |\n")
            f.write("|-----|------|-------|-------|-------|------|\n")
            ov = results_dict["overall"]
            f.write(f"| {ov['Accuracy']:.2f} | {ov['Edit']:.2f} | "
                    f"{ov['F1@10']:.2f} | {ov['F1@25']:.2f} | {ov['F1@50']:.2f} | **{ov['Avg']:.2f}** |\n")

        print(f"  -> Saved Markdown: {md_path}")

    results = {
        "model": model_id,
        "device": device,
        "dataset": "Breakfast",
        "timestamp": datetime.datetime.now().isoformat(),
        "hyperparameters": {
            "eps": config.eps, "alpha": config.alpha,
            "radius": config.radius, "rho": config.rho,
            "balanced_ot": True
        },
        "splits": {
            "split1": {
                "Accuracy": final_metrics['Accuracy'],
                "Edit": final_metrics['Edit'],
                "F1@10": final_metrics['F1@10'],
                "F1@25": final_metrics['F1@25'],
                "F1@50": final_metrics['F1@50']
            }
        },
        "overall": {
            **final_metrics,
            "Avg": avg_score
        },
        "per_video_results": video_results
    }

    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    save_results(results, f"breakfast_subset_detailed_{timestamp}")

if __name__ == "__main__":
    evaluate_breakfast_detailed()