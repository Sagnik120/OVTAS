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

# Configuration
device = "mps" if torch.backends.mps.is_available() else "cpu"
model_family = "siglip"
model_id = "google/siglip-base-patch16-224"
dataset_dir = "data/breakfast"
results_dir = "ovtas/results"

def save_results(results_dict: dict, filename: str):
    """Save results as JSON and a human-readable markdown table."""
    os.makedirs(results_dir, exist_ok=True)

    # Save JSON
    json_path = os.path.join(results_dir, filename + ".json")
    with open(json_path, "w") as f:
        json.dump(results_dict, f, indent=2)
    print(f"  -> Saved JSON: {json_path}")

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

def evaluate_split(split_name: str, vlm, config, dataset_dir: str):
    """Evaluate on a single split."""
    print(f"\n--- Running Breakfast {split_name} ---")
    dataset = BreakfastDataset(root_dir=dataset_dir, split=split_name, fps_align=True)
    action_labels = dataset._get_action_labels()

    split_evaluator = Evaluator(thresholds=[0.1, 0.25, 0.5])

    for i in tqdm(range(len(dataset)), desc=f"Processing {split_name}"):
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

        split_evaluator.add_prediction(pred_str, gt_str)

    return split_evaluator.get_metrics()

def evaluate_breakfast():
    """Main evaluation function."""
    print(f"Loading {model_id} on {device}...")
    vlm = get_vlm_model(model_family, model_id, device)

    # Paper Hyperparameters for Breakfast (OVTAS)
    # Using same parameters as GTEA for initial validation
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

    # Evaluate on test split (since we only have a subset)
    splits = ["split1"]  # Using split1 as our test set for the subset
    all_split_metrics = {}
    overall_evaluator = Evaluator(thresholds=[0.1, 0.25, 0.5])

    for split in splits:
        print(f"\n--- Running Breakfast {split} ---")
        dataset = BreakfastDataset(root_dir=dataset_dir, split=split, fps_align=True)
        action_labels = dataset._get_action_labels()

        split_evaluator = Evaluator(thresholds=[0.1, 0.25, 0.5])

        for i in tqdm(range(len(dataset)), desc=f"Processing {split}"):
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

            split_evaluator.add_prediction(pred_str, gt_str)
            overall_evaluator.add_prediction(pred_str, gt_str)

        # Per-split results
        split_metrics = split_evaluator.get_metrics()
        all_split_metrics[split] = split_metrics
        print(f"Results for {split}:")
        print(f"  Acc: {split_metrics['Accuracy']:.2f} | Edit: {split_metrics['Edit']:.2f} | "
              f"F1@10: {split_metrics['F1@10']:.2f} | F1@25: {split_metrics['F1@25']:.2f} | "
              f"F1@50: {split_metrics['F1@50']:.2f}")

    # Overall averaged metrics
    print("\n==============================================")
    print("FINAL AVERAGE RESULTS")
    print("==============================================")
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
        "splits": all_split_metrics,
        "overall": final_metrics,
    }

    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    save_results(results, f"breakfast_subset_{timestamp}")

    # Overall averaged metrics
    print("\n==============================================")
    print("FINAL AVERAGE RESULTS")
    print("==============================================")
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
        "splits": all_split_metrics,
        "overall": final_metrics,
    }

    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    save_results(results, f"breakfast_subset_{timestamp}")

if __name__ == "__main__":
    evaluate_breakfast()