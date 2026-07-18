from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

from svd_compression import (
    compress_channel,
    find_optimal_rank,
   rank_from_percentage
)

from metrics import calculate_psnr, compression_ratio


image = Image.open("image1/test.jpg")

img_array = np.array(image)

print("Original image shape:")
print(img_array.shape)


R = img_array[:, :, 0]
G = img_array[:, :, 1]
B = img_array[:, :, 2]


print("\n===== Compression Mode =====")
print("1. Manual Rank (k)")
print("2. Energy Percentage")
print("3. Auto Recommendation")

choice = input("Choose mode (1/2/3): ")

if choice == "1":
    k = int(input("Enter number of singular values (k): "))
elif choice == "2":
    percent = float(input("Enter k value directly (e.g. 60 means k=60): "))
    k = rank_from_percentage(R.shape, percent)
    print(f"k = {k}")
elif choice == "3":
    k = max(find_optimal_rank(R, 0.98), 30)
    print(f"Recommended Rank = {k}")
else:
    print("Invalid choice. Using default k = 50")
    k = 50

print(f"Final compression rank (k) = {k}")



R_compressed = compress_channel(R, k)
G_compressed = compress_channel(G, k)
B_compressed = compress_channel(B, k)


compressed_image = np.stack(
    [
        R_compressed,
        G_compressed,
        B_compressed
    ],
    axis=2
)


compressed_image = np.clip(
    compressed_image,
    0,
    255
)


compressed_image = compressed_image.astype(np.uint8)

psnr = calculate_psnr(img_array, compressed_image)

ratio = compression_ratio(R.shape, k)

print(f"PSNR : {psnr:.2f} dB")
print(f"Compression Ratio : {ratio:.2f}:1")


compressed_pil = Image.fromarray(compressed_image)

compressed_pil.save("output/compressed_image1.jpg")

print("Compressed image saved successfully!")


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