import numpy as np

def run_random_uniform(similarity_matrix):
    """
    Random-Uniform Baseline
    Assigns a random label to each frame.
    similarity_matrix: (T, N)
    """
    T, N = similarity_matrix.shape
    return np.random.randint(0, N, size=T)
