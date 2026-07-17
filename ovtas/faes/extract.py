import torch
import torch.nn.functional as F
from typing import List, Any
from .vlm_models import BaseVLM

def construct_text_prompts(action_labels: List[str]) -> List[str]:
    """
    Constructs natural language prompts from raw action labels.
    E.g., "pour_coffee" -> "pour coffee".
    """
    return [label.replace('_', ' ') for label in action_labels]

def extract_text_embeddings(vlm: BaseVLM, action_labels: List[str], batch_size: int = 16) -> torch.Tensor:
    """
    Extracts and L2 normalizes text embeddings for a list of action labels.
    Returns: A (N x C) tensor of L2-normalized action text embeddings.
    """
    prompts = construct_text_prompts(action_labels)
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
