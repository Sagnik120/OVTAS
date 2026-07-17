import torch
from torch.utils.data import Dataset
from abc import ABC, abstractmethod
from typing import Tuple, List, Any

class BaseTASDataset(Dataset, ABC):
    """
    Base class for Temporal Action Segmentation datasets in OVTAS.
    """
    def __init__(self, root_dir: str, split: str = 'test'):
        self.root_dir = root_dir
        self.split = split
        self.video_names = self._load_split()
        self.action_labels = self._get_action_labels()
        
    @abstractmethod
    def _load_split(self) -> List[str]:
        """Returns a list of video identifiers for the current split."""
        pass
        
    @abstractmethod
    def _get_action_labels(self) -> List[str]:
        """Returns the sorted unique list of all action classes."""
        pass

    @abstractmethod
    def __len__(self) -> int:
        pass
        
    @abstractmethod
    def __getitem__(self, idx: int) -> Tuple[List[Any], torch.Tensor, str]:
        """
        Returns:
            frames: List of images (PIL or numpy) aligned with GT.
            gt_labels: Tensor of integer class indices per frame.
            video_name: Identifier string for the video.
        """
        pass
