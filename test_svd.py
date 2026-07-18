import numpy as np
from svd_compression import compress_channel


image = np.random.rand(100, 100)


compressed = compress_channel(image, 10)


print("Original shape:", image.shape)
print("Compressed shape:", compressed.shape)

print("Done!")
