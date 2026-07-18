import numpy as np


def calculate_psnr(original, compressed):
    mse = np.mean((original.astype(np.float64) - compressed.astype(np.float64)) ** 2)

    if mse == 0:
        return float("inf")

    max_pixel = 255.0

    psnr = 20 * np.log10(max_pixel / np.sqrt(mse))

    return psnr


def compression_ratio(original_shape, k):
    rows, cols = original_shape

    original_storage = rows * cols

    compressed_storage = k * (rows + cols + 1)

    ratio = original_storage / compressed_storage

    return ratio