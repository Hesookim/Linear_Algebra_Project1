import numpy as np

def compress_channel(channel, k):
    """
    Compress a single image channel using SVD low-rank approximation.

    Parameters:
        channel (np.ndarray): 2D array (height x width) representing one color channel.
        k (int): Number of singular values/vectors to keep.

    Returns:
        np.ndarray: Compressed channel (same shape as input) with rank k.
    """
    # Perform Singular Value Decomposition
    # U: left singular vectors, S: singular values, VT: right singular vectors (transposed)
    U, S, VT = np.linalg.svd(channel, full_matrices=False)

    # Keep only the first k singular values and corresponding vectors
    U_k = U[:, :k]              # First k columns of U
    S_k = np.diag(S[:k])        # Diagonal matrix of first k singular values
    VT_k = VT[:k, :]            # First k rows of VT

    # Reconstruct the approximated matrix: A_k = U_k * S_k * VT_k
    compressed_channel = U_k @ S_k @ VT_k
    return compressed_channel


def find_optimal_rank(channel, energy_threshold=0.95):
    """
    Determine the minimum rank k needed to preserve a given fraction of total energy.

    Energy is defined as the sum of squared singular values.
    This function computes the cumulative energy and finds the first k where
    the cumulative energy reaches the threshold.

    Parameters:
        channel (np.ndarray): 2D image channel.
        energy_threshold (float): Desired fraction of energy to preserve (between 0 and 1).

    Returns:
        int: The optimal rank k.
    """
    # Compute SVD but only need the singular values (S)
    _, S, _ = np.linalg.svd(channel, full_matrices=False)

    # Compute cumulative sum of squared singular values (energy)
    energy = np.cumsum(S ** 2)
    # Normalize by total energy to get cumulative energy fraction
    energy = energy / energy[-1]

    # Find the first index where cumulative energy >= threshold
    # argmax returns the first True index; +1 converts from 0-based to rank count
    k = np.argmax(energy >= energy_threshold) + 1
    return k


def rank_from_energy(channel, percentage):
    """
    Similar to find_optimal_rank but takes percentage as input (0-100).

    This is used in the Streamlit app for the "Energy Percentage" mode.

    Parameters:
        channel (np.ndarray): 2D image channel.
        percentage (float): Desired energy percentage (e.g., 95 for 95%).

    Returns:
        int: The rank k that preserves at least the given percentage of energy.
    """
    # Compute SVD and get singular values
    _, S, _ = np.linalg.svd(channel, full_matrices=False)

    # Total energy (sum of squared singular values)
    total_energy = np.sum(S ** 2)
    # Cumulative energy
    cumulative_energy = np.cumsum(S ** 2)

    # Convert cumulative energy to percentage
    cumulative_energy_percent = (cumulative_energy / total_energy) * 100

    # Find first k where cumulative percentage >= desired percentage
    k = np.argmax(cumulative_energy_percent >= percentage) + 1
    return k


def rank_from_compression_percentage(channel_shape, compression_percent):
    """
    Calculate the rank k required to achieve a target compression ratio.

    The compression ratio is defined as:
        ratio = (rows * cols) / (k * (rows + cols + 1))
    Given a desired reduction in storage size (compression_percent),
    we compute target_ratio = 100 / (100 - compression_percent).
    Then we solve for k and round up to the nearest integer.

    Parameters:
        channel_shape (tuple): (rows, cols) of the image channel.
        compression_percent (float): Desired percentage of size reduction (0 to 99).
            Example: 90 means reduce storage to 10% of original (90% compression).

    Returns:
        int: The rank k that achieves at least the desired compression.
    """
    rows, cols = channel_shape
    max_rank = min(rows, cols)   # Maximum possible rank

    # If no compression requested, keep full rank
    if compression_percent <= 0:
        return max_rank

    # Avoid division by zero; cap at 99% maximum compression
    if compression_percent >= 100:
        compression_percent = 99

    # Target ratio: original_size / compressed_size
    # e.g., 90% compression -> target ratio = 100 / (100-90) = 10
    target_ratio = 100 / (100 - compression_percent)

    # Solve for k using the compression ratio formula:
    # ratio = (rows*cols) / (k*(rows+cols+1))
    # => k = (rows*cols) / (ratio * (rows+cols+1))
    k = (rows * cols) / (target_ratio * (rows + cols + 1))
    k = int(np.ceil(k))   # Round up to ensure we meet or exceed target

    # Clamp k to valid range [1, max_rank]
    if k > max_rank:
        k = max_rank
    if k < 1:
        k = 1
    return k