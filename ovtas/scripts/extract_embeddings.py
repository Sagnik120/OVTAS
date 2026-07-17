import os
import torch
import numpy as np
from ovtas.configs.config import get_args_and_config
from ovtas.datasets.gtea import GTEADataset
from ovtas.faes.vlm_models import get_vlm_model
from ovtas.faes.extract import extract_text_embeddings, extract_frame_embeddings

def main():
    args, config = get_args_and_config()
    
    # Setup paths
    dataset = GTEADataset(root_dir=config.dataset.base_path, split='test', fps_align=config.dataset.fps_align)
    action_labels = dataset.action_labels
    
    # Load VLM
    vlm = get_vlm_model(config.vlm.family, config.vlm.model_id)
    
    # Cache directory
    cache_dir = os.path.join(config.dataset.base_path, "cache", config.vlm.family)
    os.makedirs(cache_dir, exist_ok=True)
    
    # Extract text embeddings
    # Action/text embeddings are cached once per dataset+VLM, not per video
    # because the action set doesn't change across videos.
    print("Extracting text embeddings...")
    text_embeddings = extract_text_embeddings(vlm, action_labels, dataset_name=config.dataset.name, batch_size=config.vlm.batch_size)
    torch.save(text_embeddings, os.path.join(cache_dir, "text_embeddings.pt"))
    print("Text embeddings saved.")
    
    # Extract frame embeddings
    print("Extracting frame embeddings...")
    for i in range(len(dataset)):
        frames, gt, video_name = dataset[i]
        print(f"Processing {video_name} ({len(frames)} frames)...")
        if len(frames) > 0:
            frame_emb = extract_frame_embeddings(vlm, frames, batch_size=config.vlm.batch_size)
            torch.save(frame_emb, os.path.join(cache_dir, f"{video_name}_frames.pt"))
            
if __name__ == "__main__":
    main()
