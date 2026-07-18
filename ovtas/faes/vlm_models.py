import torch
from abc import ABC, abstractmethod
from transformers import AutoProcessor, AutoModel

class BaseVLM(ABC):
    @abstractmethod
    def get_text_embeddings(self, texts: list[str]) -> torch.Tensor:
        pass
    
    @abstractmethod
    def get_image_embeddings(self, images: list) -> torch.Tensor:
        pass

class SigLIPModel(BaseVLM):
    def __init__(self, model_id: str = "google/siglip-base-patch16-224", device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        self.model = AutoModel.from_pretrained(model_id).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(model_id)
        
    @torch.no_grad()
    def get_text_embeddings(self, texts: list[str]) -> torch.Tensor:
        inputs = self.processor(text=texts, padding="max_length", return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        text_features = self.model.get_text_features(**inputs).pooler_output
        return text_features
        
    @torch.no_grad()
    def get_image_embeddings(self, images: list) -> torch.Tensor:
        inputs = self.processor(images=images, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        image_features = self.model.get_image_features(**inputs).pooler_output
        return image_features

def get_vlm_model(family: str, model_id: str, device: str = "cuda" if torch.cuda.is_available() else "cpu") -> BaseVLM:
    if family.lower() == "siglip":
        return SigLIPModel(model_id, device)
    else:
        raise NotImplementedError(f"VLM family {family} not supported yet.")
