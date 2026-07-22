from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

from svd_compression import (
    compress_channel,
    find_optimal_rank,
    rank_from_energy,
    rank_from_compression_percentage
)
from metrics import calculate_psnr, compression_ratio

# Load Image and Extract Channels

# Open the image file and convert to RGB (ensures 3 channels)
image = Image.open("image2/test.jpg")
img_array = np.array(image)
print("Original image shape:", img_array.shape)  # (height, width, 3)

# Separate RGB channels for independent processing
R = img_array[:, :, 0]  # Red channel
G = img_array[:, :, 1]  # Green channel
B = img_array[:, :, 2]  # Blue channel

# User Interaction: Select Compression Mode

print("\n===== Compression Mode =====")
print("1. Manual Rank (k)")
print("2. Energy Percentage (e.g., 95 means keep 95% energy)")
print("3. Compression Percentage (e.g., 90 means reduce size by 90%)")
print("4. Auto Recommendation")

choice = input("Choose mode (1/2/3/4): ")

# Determine the rank k based on user's choice
if choice == "1":
    k = int(input("Enter number of singular values (k): "))
elif choice == "2":
    percent = float(input("Enter Energy Percentage (e.g., 95): "))
    # Compute k to preserve at least 'percent' % of total energy
    k = rank_from_energy(R, percent)
    print(f"k = {k}")
elif choice == "3":
    comp_percent = float(input("Enter Compression Percentage (e.g., 90): "))
    # Compute k to achieve the desired reduction in storage size
    k = rank_from_compression_percentage(R.shape, comp_percent)
    print(f"k = {k}")
elif choice == "4":
    # Automatically recommend k: keep 98% energy, but at least 30
    k = max(find_optimal_rank(R, 0.98), 30)
    print(f"Recommended Rank = {k}")
else:
    print("Invalid choice. Using default k = 50")
    k = 50

print(f"Final compression rank (k) = {k}")

# Compress Each Channel and Reconstruct Image

# Apply SVD compression independently to each channel
R_compressed = compress_channel(R, k)
G_compressed = compress_channel(G, k)
B_compressed = compress_channel(B, k)

# Stack compressed channels back into an RGB image
compressed_image = np.stack([R_compressed, G_compressed, B_compressed], axis=2)

# Ensure pixel values are in valid range [0, 255] and convert to uint8
compressed_image = np.clip(compressed_image, 0, 255).astype(np.uint8)

# Evaluate Compression Quality

# Calculate PSNR (Peak Signal-to-Noise Ratio) between original and compressed
psnr = calculate_psnr(img_array, compressed_image)

# Calculate theoretical compression ratio
ratio = compression_ratio(R.shape, k)

print(f"PSNR : {psnr:.2f} dB")
print(f"Compression Ratio : {ratio:.2f}:1")

# Save the Compressed Image

compressed_pil = Image.fromarray(compressed_image)
compressed_pil.save("output/compressed_image2.jpg")
print("Compressed image saved successfully!")

# Display Original and Compressed Side-by-Side

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.title("Original Image")
plt.imshow(img_array)
plt.axis("off")

plt.subplot(1, 2, 2)
plt.title(f"SVD Compression k={k}")
plt.imshow(compressed_image)
plt.axis("off")

plt.show()