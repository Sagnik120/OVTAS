import torch
import torch.nn.functional as F
from typing import List, Any
from .vlm_models import BaseVLM

def construct_text_prompts(action_labels: List[str], dataset_name: str = "gtea") -> List[str]:
    """
    Constructs natural language prompts from raw action labels using a per-dataset strategy.
    """
    prompts = []
    for label in action_labels:
        if dataset_name.lower() == "gtea":
            # GTEA needs verb attachment / cleaning
            prompts.append(label.replace('_', ' '))
        elif dataset_name.lower() in ["breakfast", "50salads"]:
            prompts.append(label.replace('_', ' '))
        else:
            prompts.append(label.replace('_', ' '))
    return prompts

def extract_text_embeddings(vlm: BaseVLM, action_labels: List[str], dataset_name: str = "gtea", batch_size: int = 16) -> torch.Tensor:
    """
    Extracts and L2 normalizes text embeddings for a list of action labels.
    Returns: A (N x C) tensor of L2-normalized action text embeddings.
    """
    prompts = construct_text_prompts(action_labels, dataset_name)
    all_embeddings = []
    
    for i in range(0, len(prompts), batch_size):
        batch_prompts = prompts[i:i+batch_size]
        emb = vlm.get_text_embeddings(batch_prompts)
        emb = F.normalize(emb, p=2, dim=-1)
        all_embeddings.append(emb)
        
    return torch.cat(all_embeddings, dim=0)

def extract_frame_embeddings(vlm: BaseVLM, frames: List[Any], batch_size: int = 16) -> torch.Tensor:
    """
    Extracts and L2 normalizes image embeddings for a list of video frames (PIL images or np arrays).
    Returns: X (T x C) tensor of L2-normalized frame image embeddings.
    """
    all_embeddings = []
    
    for i in range(0, len(frames), batch_size):
        batch_frames = frames[i:i+batch_size]
        emb = vlm.get_image_embeddings(batch_frames)
        emb = F.normalize(emb, p=2, dim=-1)
        all_embeddings.append(emb)
        
    return torch.cat(all_embeddings, dim=0)
