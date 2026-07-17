import numpy as np
from typing import List, Callable, Tuple
from collections import Counter

def get_equal_splits(T: int, K: int) -> List[Tuple[int, int]]:
    """Returns K contiguous bin boundaries [start, end) for T frames."""
    edges = [int((k * T) / K) for k in range(K + 1)]
    return [(edges[i], edges[i+1]) for i in range(K)]

def run_equal_splits_mean(similarity_matrix: np.ndarray, K: int) -> np.ndarray:
    """
    Equal-Splits Mean:
    Scores each class by mean similarity in the bin and takes argmax.
    """
    T, N = similarity_matrix.shape
    splits = get_equal_splits(T, K)
    preds = np.zeros(T, dtype=int)
    
    for (start, end) in splits:
        if start == end: continue
        bin_sim = similarity_matrix[start:end]
        mean_sim = bin_sim.mean(axis=0)
        best_class = np.argmax(mean_sim)
        preds[start:end] = best_class
        
    return preds

def run_equal_splits_vote(similarity_matrix: np.ndarray, K: int) -> np.ndarray:
    """
    Equal-Splits Vote:
    Takes per-frame winners, then chooses the modal class in the bin.
    """
    T, N = similarity_matrix.shape
    splits = get_equal_splits(T, K)
    preds = np.zeros(T, dtype=int)
    frame_preds = np.argmax(similarity_matrix, axis=1)
    
    for (start, end) in splits:
        if start == end: continue
        bin_preds = frame_preds[start:end]
        modal_class = Counter(bin_preds).most_common(1)[0][0]
        preds[start:end] = modal_class
        
    return preds

def run_equal_splits_nrp(similarity_matrix: np.ndarray, K: int, lam: float = 0.1) -> np.ndarray:
    """
    Equal-Splits Non-Repetition-Penalty (NRP):
    Dynamic programming decoder that discourages repeating the same class in adjacent bins.
    """
    T, N = similarity_matrix.shape
    splits = get_equal_splits(T, K)
    
    # Precompute bin scores (using mean similarity)
    S_bins = np.zeros((K, N))
    for k, (start, end) in enumerate(splits):
        if start < end:
            S_bins[k] = similarity_matrix[start:end].mean(axis=0)
            
    # DP table: DP[k, c] is max score for bins 0..k ending in class c
    DP = np.zeros((K, N))
    backtrack = np.zeros((K, N), dtype=int)
    
    DP[0] = S_bins[0]
    
    for k in range(1, K):
        for c in range(N):
            # Previous bin scores if we transition to c
            prev_scores = DP[k-1].copy()
            # Apply penalty for same class
            prev_scores[c] -= lam
            
            best_prev_c = np.argmax(prev_scores)
            DP[k, c] = S_bins[k, c] + prev_scores[best_prev_c]
            backtrack[k, c] = best_prev_c
            
    # Backtrack
    bin_labels = np.zeros(K, dtype=int)
    bin_labels[-1] = np.argmax(DP[-1])
    for k in range(K-1, 0, -1):
        bin_labels[k-1] = backtrack[k, bin_labels[k]]
        
    # Expand to frames
    preds = np.zeros(T, dtype=int)
    for k, (start, end) in enumerate(splits):
        preds[start:end] = bin_labels[k]
        
    return preds
