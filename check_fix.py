import torch
from ovtas.faes.vlm_models import SigLIPModel

vlm = SigLIPModel()
texts = ["pour coffee", "cut orange", "take bowl"]
emb = vlm.get_text_embeddings(texts)
print("Shape:", emb.shape)
print("First 5 values per prompt:")
for t, e in zip(texts, emb):
    print(f"  {t}: {e[:5]}")

# Check they're actually different from each other
print("\nAre embeddings distinct?")
print("pour coffee vs cut orange, max abs diff:", (emb[0] - emb[1]).abs().max().item())

# Also verify image embeddings work
from PIL import Image
import numpy as np
dummy_img1 = Image.fromarray(np.random.randint(0,255,(224,224,3),dtype=np.uint8))
dummy_img2 = Image.fromarray(np.random.randint(0,255,(224,224,3),dtype=np.uint8))
img_emb = vlm.get_image_embeddings([dummy_img1, dummy_img2])
print("\nImage embedding shape:", img_emb.shape)
print("Image embeddings distinct:", (img_emb[0]-img_emb[1]).abs().max().item())
