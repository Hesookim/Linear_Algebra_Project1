import numpy as np
from svd_compression import compress_channel

# Create a random 100x100 grayscale image (simulating a single channel)
# Values are in range [0, 1) — this is just for testing the compression function
image = np.random.rand(100, 100)

# Compress the image using SVD with rank k = 10
# This keeps only the 10 most significant singular values/vectors
compressed = compress_channel(image, 10)

# Print the shapes to verify that the output has the same dimensions as input
print("Original shape:", image.shape)
print("Compressed shape:", compressed.shape)

# Confirm successful execution
print("Done!")