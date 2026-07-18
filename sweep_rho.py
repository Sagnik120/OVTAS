import os
import json
import datetime
import torch
import numpy as np
from ovtas.datasets.gtea import GTEADataset
from ovtas.faes.extract import extract_text_embeddings, extract_frame_embeddings
from ovtas.faes.vlm_models import get_vlm_model
from ovtas.smts.wrapper import run_smts_decoder
from ovtas.metrics.evaluator import Evaluator

# Configuration
device = "mps" if torch.backends.mps.is_available() else "cpu"
model_family = "siglip"
model_id = "google/siglip-large-patch16-384"
dataset_dir = "data/gtea"
results_dir = "ovtas/results"

def count_segments(labels):
    if len(labels) == 0:
        return 0
    changes = 0
    for i in range(1, len(labels)):
        if labels[i] != labels[i-1]:
            changes += 1
    return changes + 1

def run_sweep():
    video_id = "S1_Cheese_C1"
    print(f"Loading GTEA split1 to find {video_id}...")
    dataset = GTEADataset(root_dir=dataset_dir, split="split1", fps_align=True)
    action_labels = dataset._get_action_labels()
    
    # Find the target video
    video_idx = -1
    for idx in range(len(dataset)):
        if dataset.video_names[idx] == video_id:
            video_idx = idx
            break
            
    if video_idx == -1:
        raise ValueError(f"Could not find video {video_id} in split1")
        
    frames, gt_tensor, _ = dataset[video_idx]
    gt_np = gt_tensor.numpy()
    gt_str = np.array([action_labels[g] for g in gt_np])
    gt_seg_count = count_segments(gt_str)
    
    # 1. Feature Extraction (run once)
    print(f"Loading VLM {model_id} on {device}...")
    vlm = get_vlm_model(model_family, model_id, device)
    
    print(f"Extracting features for {video_id}...")
    text_embeddings = extract_text_embeddings(vlm, action_labels, dataset_name="gtea")
    image_embeddings = extract_frame_embeddings(vlm, frames, batch_size=8)
    similarity_matrix = (image_embeddings @ text_embeddings.T).cpu().numpy()
    
    # Sweep rho
    rhos = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8]
    sweep_results = []
    
    for rho in rhos:
        print(f"Testing rho={rho} on video {video_id}...")
        
        class TempConfig:
            pass
        config = TempConfig()
        config.rho = rho
        config.eps = 0.07
        config.alpha = 0.5
        config.radius = 0.04
        config.ub_frames = False
        config.ub_actions = False
        config.lambda_frames = 0.11
        config.lambda_actions = 0.01
        
        # Run ASOT decoder
        preds_np = run_smts_decoder(similarity_matrix, config)
        pred_str = np.array([action_labels[p] for p in preds_np])
        
        # Evaluate
        evaluator = Evaluator(thresholds=[0.1, 0.25, 0.5])
        evaluator.add_prediction(pred_str, gt_str)
        metrics = evaluator.get_metrics()
        
        pred_seg_count = count_segments(pred_str)
        
        metrics_dict = {
            "rho": rho,
            "pred_segments": pred_seg_count,
            "gt_segments": gt_seg_count,
            "Accuracy": metrics["Accuracy"],
            "Edit": metrics["Edit"],
            "F1@10": metrics["F1@10"],
            "F1@25": metrics["F1@25"],
            "F1@50": metrics["F1@50"]
        }
        sweep_results.append(metrics_dict)
        
        print(f"  Result: Segments={pred_seg_count} (GT={gt_seg_count}) | "
              f"Acc={metrics['Accuracy']:.2f} | Edit={metrics['Edit']:.2f} | "
              f"F1@10={metrics['F1@10']:.2f} | F1@25={metrics['F1@25']:.2f} | F1@50={metrics['F1@50']:.2f}")

    print("RHO SWEEP COMPLETE")
    
    # Save files
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(results_dir, exist_ok=True)
    
    # Save JSON
    json_path = os.path.join(results_dir, f"rho_sweep_{video_id}_{timestamp}.json")
    with open(json_path, "w") as f:
        json.dump({"video_id": video_id, "sweep": sweep_results}, f, indent=2)
        
    # Save MD
    md_path = os.path.join(results_dir, f"rho_sweep_{video_id}_{timestamp}.md")
    with open(md_path, "w") as f:
        f.write(f"# Rho Sweep Results for {video_id}\n\n")
        f.write(f"**Date:** {datetime.datetime.now().isoformat()}  \n")
        f.write(f"**Model:** `{model_id}`  \n")
        f.write(f"**GT Segments:** {gt_seg_count}  \n\n")
        f.write("| Rho | Pred Segs | Acc | Edit | F1@10 | F1@25 | F1@50 |\n")
        f.write("|-----|-----------|-----|------|-------|-------|-------|\n")
        for r in sweep_results:
            f.write(f"| {r['rho']} | {r['pred_segments']} | {r['Accuracy']:.2f} | "
                    f"{r['Edit']:.2f} | {r['F1@10']:.2f} | {r['F1@25']:.2f} | {r['F1@50']:.2f} |\n")
                    
    print(f"Saved results to:\n- {json_path}\n- {md_path}")

if __name__ == "__main__":
    run_sweep()
