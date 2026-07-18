import numpy as np


def compress_channel(channel, k):


    U, S, VT = np.linalg.svd(channel, full_matrices=False)

    U_k = U[:, :k]
    S_k = np.diag(S[:k])
    VT_k = VT[:k, :]

    compressed_channel = U_k @ S_k @ VT_k

    return compressed_channel

def find_optimal_rank(channel, energy_threshold=0.95):
    

    _, S, _ = np.linalg.svd(channel, full_matrices=False)

    energy = np.cumsum(S ** 2)

    energy = energy / energy[-1]

    k = np.argmax(energy >= energy_threshold) + 1

    return k


def rank_from_percentage(channel_shape, percent):
 
    rows, cols = channel_shape
    max_rank = min(rows, cols)

    k = int(percent)
    
    if k > max_rank:
        k = max_rank
    
    if k < 1:
        k = 1
    
    return k