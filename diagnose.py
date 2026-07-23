import os
import cv2
import torch
import numpy as np
from ovtas.datasets.gtea import GTEADataset
from ovtas.faes.extract import extract_text_embeddings, extract_frame_embeddings, construct_text_prompts
from ovtas.faes.vlm_models import get_vlm_model
from ovtas.smts.wrapper import run_smts_decoder

# Load first video from split1
dataset_dir = "data/gtea"
dataset = GTEADataset(root_dir=dataset_dir, split="split1", fps_align=True)
action_labels = dataset._get_action_labels()

# Pick the first video
frames, gt_tensor, video_name = dataset[0]
gt_np = gt_tensor.numpy()

# Run inference on this video to get predictions
device = "mps" if torch.backends.mps.is_available() else "cpu"
vlm = get_vlm_model("siglip", "google/siglip-large-patch16-384", device)

class OVTASConfig:
    rho = 0.1
    eps = 0.07
    alpha = 0.5
    radius = 0.04
    ub_frames = False
    ub_actions = False
    lambda_frames = 0.11
    lambda_actions = 0.01

config = OVTASConfig()

text_embeddings = extract_text_embeddings(vlm, action_labels, dataset_name="gtea")
image_embeddings = extract_frame_embeddings(vlm, frames, batch_size=8)
similarity_matrix = (image_embeddings @ text_embeddings.T).cpu().numpy()
preds_np = run_smts_decoder(similarity_matrix, config)

# CHECK 1: Segment count / over-segmentation
def count_segments(labels):
    if len(labels) == 0:
        return 0
    changes = 0
    for i in range(1, len(labels)):
        if labels[i] != labels[i-1]:
            changes += 1
    return changes + 1

pred_segments = count_segments(preds_np)
gt_segments = count_segments(gt_np)
ratio = pred_segments / gt_segments if gt_segments > 0 else 0

print("--- DIAGNOSTIC CHECK 1 ---")
print(f"Video Name: {video_name}")
print(f"Number of frames (predicted): {len(preds_np)}")
print(f"Number of frames (GT): {len(gt_np)}")
print(f"Number of contiguous segments (predicted): {pred_segments}")
print(f"Number of contiguous segments (GT): {gt_segments}")
print(f"Ratio of predicted segments to GT segments: {ratio:.4f}")

# CHECK 2: Frame/annotation alignment
video_path = os.path.join(dataset_dir, "Videos", video_name + ".mp4")
cap = cv2.VideoCapture(video_path)
raw_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
orig_fps = cap.get(cv2.CAP_PROP_FPS)
cap.release()

gt_file_path = os.path.join(dataset_dir, "groundTruth", video_name + ".txt")
with open(gt_file_path, "r") as f:
    gt_lines = [l.strip() for l in f if l.strip()]
gt_annotation_count = len(gt_lines)

# Stride logic used:
target_fps = 15.0
stride = max(1, int(round(orig_fps / target_fps)))

print("\n--- DIAGNOSTIC CHECK 2 ---")
print(f"Number of frames actually extracted from raw video file: {len(frames)}")
print(f"Raw frame count in video file: {raw_frame_count}")
print(f"Number of entries in GTEA ground-truth annotation file: {gt_annotation_count}")
print(f"Original FPS: {orig_fps:.2f}")
print(f"Stride value used during extraction: {stride}")
# Check alignment
expected_extracted = len(range(0, raw_frame_count, stride))
matches_gt = len(frames) == gt_annotation_count
clean_ratio = len(frames) / gt_annotation_count
print(f"Extracted frames match GT annotation length 1:1: {matches_gt} (Extracted: {len(frames)}, GT: {gt_annotation_count}, Ratio: {clean_ratio:.4f})")

# CHECK 3: Text prompt construction
print("\n--- DIAGNOSTIC CHECK 3 ---")
sample_raw_labels = action_labels[:6]
prompts = construct_text_prompts(sample_raw_labels, dataset_name="gtea")
for raw, prompt in zip(sample_raw_labels, prompts):
    print(f"Raw Label: '{raw}' -> Prompt String: '{prompt}'")
