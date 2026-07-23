import os
import cv2
import torch
import numpy as np
from typing import Tuple, List, Any
from .base import BaseTASDataset

class BreakfastDataset(BaseTASDataset):
    def __init__(self, root_dir: str, split: str = 'split1', fps_align: bool = True):
        self.fps_align = fps_align
        self.mapping_file = os.path.join(root_dir, 'mapping.txt')
        self.gt_dir = os.path.join(root_dir, 'groundTruth')
        self.videos_dir = os.path.join(root_dir, 'Videos')
        self.split_name = split
        
        self.action_to_idx = {}
        self.idx_to_action = {}
        self._load_mapping()
        super().__init__(root_dir, split)

    def _load_mapping(self):
        if not os.path.exists(self.mapping_file):
            return
        with open(self.mapping_file, 'r') as f:
            for line in f:
                if not line.strip():
                    continue
                idx_str, name = line.strip().split(' ', 1)
                idx = int(idx_str)
                self.action_to_idx[name] = idx
                self.idx_to_action[idx] = name
                
    def _get_action_labels(self) -> List[str]:
        return [self.idx_to_action[i] for i in range(len(self.idx_to_action))]
        
    def _load_split(self) -> List[str]:
        split_file = os.path.join(self.root_dir, 'splits', f'test.{self.split_name}.bundle')
        if not os.path.exists(split_file):
            # Fallback to listing whatever is in groundTruth
            if not os.path.exists(self.gt_dir):
                return []
            files = os.listdir(self.gt_dir)
            videos = sorted([f.replace('.txt', '') for f in files if f.endswith('.txt')])
        else:
            with open(split_file, 'r') as f:
                videos = [line.strip().replace('.txt', '') for line in f if line.strip()]
        
        # Filter to only videos we have downloaded
        available_vids = []
        for vid in videos:
            gt_exists = os.path.exists(os.path.join(self.gt_dir, vid + '.txt'))
            vid_exists = os.path.exists(os.path.join(self.videos_dir, vid + '.avi'))
            if gt_exists and vid_exists:
                available_vids.append(vid)
        return available_vids
        
    def __len__(self) -> int:
        return len(self.video_names)

    def __getitem__(self, idx: int) -> Tuple[List[Any], torch.Tensor, str]:
        video_name = self.video_names[idx]
        gt_path = os.path.join(self.gt_dir, video_name + '.txt')
        video_path = os.path.join(self.videos_dir, video_name + '.avi')
        
        with open(gt_path, 'r') as f:
            gt_labels_str = [line.strip() for line in f]
            
        gt_tensor = torch.tensor([self.action_to_idx[l] for l in gt_labels_str], dtype=torch.long)
        
        frames = []
        if os.path.exists(video_path):
            cap = cv2.VideoCapture(video_path)
            orig_fps = cap.get(cv2.CAP_PROP_FPS)
            # Typically GT is 15 FPS for Breakfast (same as GTEA)
            target_fps = 15.0 if self.fps_align else orig_fps
            stride = max(1, int(round(orig_fps / target_fps)))
            
            frame_idx = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_idx % stride == 0:
                    # Convert BGR to RGB
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append(frame_rgb)
                frame_idx += 1
            cap.release()
            
            # Align lengths
            min_len = min(len(frames), len(gt_tensor))
            frames = frames[:min_len]
            gt_tensor = gt_tensor[:min_len]
            
        return frames, gt_tensor, video_name
