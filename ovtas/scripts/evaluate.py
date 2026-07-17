import os
import numpy as np
import torch
from ovtas.configs.config import get_args_and_config
from ovtas.datasets.gtea import GTEADataset
from ovtas.metrics.evaluator import Evaluator
from ovtas.baselines.random_uniform import run_random_uniform
from ovtas.baselines.equal_splits import run_equal_splits_mean, run_equal_splits_vote, run_equal_splits_nrp
from ovtas.faes.similarity import compute_similarity_matrix

def evaluate_baseline(baseline_fn, name, dataset, text_embeddings, cache_dir, **kwargs):
    evaluator = Evaluator()
    for i in range(len(dataset)):
        _, gt, video_name = dataset[i]
        frame_emb_path = os.path.join(cache_dir, f"{video_name}_frames.pt")
        if not os.path.exists(frame_emb_path): continue
        frame_embeddings = torch.load(frame_emb_path)
        similarity_matrix = compute_similarity_matrix(frame_embeddings, text_embeddings).cpu().numpy()
        
        preds = baseline_fn(similarity_matrix, **kwargs)
        evaluator.add_prediction(preds, gt.numpy())
    
    metrics = evaluator.get_metrics()
    print(f"--- {name} ---")
    print(metrics)

def main():
    args, config = get_args_and_config()
    dataset = GTEADataset(root_dir=config.dataset.base_path, split='test', fps_align=config.dataset.fps_align)
    cache_dir = os.path.join(config.dataset.base_path, "cache", config.vlm.family)
    text_emb_path = os.path.join(cache_dir, "text_embeddings.pt")
    
    if os.path.exists(text_emb_path):
        text_embeddings = torch.load(text_emb_path)
    else:
        text_embeddings = None
        
    out_dir = os.path.join("results", config.dataset.name, config.vlm.family)
    
    # Evaluate OVTAS
    evaluator = Evaluator()
    for i in range(len(dataset)):
        _, gt, video_name = dataset[i]
        pred_path = os.path.join(out_dir, f"{video_name}_preds.npy")
        if os.path.exists(pred_path):
            preds = np.load(pred_path)
            evaluator.add_prediction(preds, gt.numpy())
            
    print("--- OVTAS (Ours) ---")
    print(evaluator.get_metrics())
    
    # Evaluate Baselines
    if config.baselines.run_all and text_embeddings is not None:
        evaluate_baseline(run_random_uniform, "Random Uniform", dataset, text_embeddings, cache_dir)
        evaluate_baseline(run_equal_splits_mean, "Equal Splits Mean", dataset, text_embeddings, cache_dir, K=len(dataset.action_labels))
        evaluate_baseline(run_equal_splits_vote, "Equal Splits Vote", dataset, text_embeddings, cache_dir, K=len(dataset.action_labels))
        evaluate_baseline(run_equal_splits_nrp, "Equal Splits NRP", dataset, text_embeddings, cache_dir, K=len(dataset.action_labels), lam=config.baselines.es_nrp_lambda)

if __name__ == "__main__":
    main()
