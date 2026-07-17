import os
import torch
import numpy as np
from ovtas.configs.config import get_args_and_config
from ovtas.datasets.gtea import GTEADataset
from ovtas.faes.similarity import compute_similarity_matrix
from ovtas.smts.wrapper import run_smts_decoder

def main():
    args, config = get_args_and_config()
    
    dataset = GTEADataset(root_dir=config.dataset.base_path, split='test', fps_align=config.dataset.fps_align)
    cache_dir = os.path.join(config.dataset.base_path, "cache", config.vlm.family)
    
    text_emb_path = os.path.join(cache_dir, "text_embeddings.pt")
    if not os.path.exists(text_emb_path):
        print(f"Text embeddings not found at {text_emb_path}. Run extract_embeddings.py first.")
        return
        
    text_embeddings = torch.load(text_emb_path)
    
    out_dir = os.path.join("results", config.dataset.name, config.vlm.family)
    os.makedirs(out_dir, exist_ok=True)
    
    print(f"Running pipeline on {len(dataset)} videos...")
    for i in range(len(dataset)):
        _, gt, video_name = dataset[i]
        frame_emb_path = os.path.join(cache_dir, f"{video_name}_frames.pt")
        
        if not os.path.exists(frame_emb_path):
            continue
            
        frame_embeddings = torch.load(frame_emb_path)
        
        # FAES
        similarity_matrix = compute_similarity_matrix(frame_embeddings, text_embeddings).cpu().numpy()
        
        # SMTS
        preds = run_smts_decoder(similarity_matrix, config.smts)
        
        # Save predictions
        np.save(os.path.join(out_dir, f"{video_name}_preds.npy"), preds)
        np.save(os.path.join(out_dir, f"{video_name}_gt.npy"), gt.numpy())
        
        print(f"Saved predictions for {video_name}")

if __name__ == "__main__":
    main()
