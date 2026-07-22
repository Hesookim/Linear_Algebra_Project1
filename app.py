import streamlit as st
from PIL import Image
import numpy as np
import io

from svd_compression import (
    compress_channel,
    rank_from_energy,
    find_optimal_rank,
    rank_from_compression_percentage
)

from metrics import (
    calculate_psnr,
    compression_ratio
)

# Page Configuration & Title

# Set the Streamlit page configuration (tab title, layout style)
st.set_page_config(page_title="SVD Image Compression", layout="wide")

# Display the main header and description
st.title("🖼 Image Compression using Singular Value Decomposition (SVD)")
st.write("Linear Algebra Project")

# Image Upload Section

# Provide a file uploader widget that accepts common image formats
uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"],
    key="image_upload"
)

# Compression Mode Selection

# Radio buttons for selecting the compression method
mode = st.radio(
    "Compression Mode",
    (
        "Manual Rank",
        "Energy Percentage",
        "Compression Percentage",
        "Auto Recommendation"
    ),
    key="compression_mode"
)

# Initialize k (rank) variable; will be set based on mode
k = None

# Mode 1: User manually selects the rank k using a slider
if mode == "Manual Rank":
    k = st.slider("Select k", min_value=1, max_value=200, value=50)

# Mode 2: User selects the percentage of energy to preserve
elif mode == "Energy Percentage":
    percentage = st.slider("Energy Percentage", min_value=80, max_value=100, value=95)

# Mode 3: User selects the desired reduction in file size (compression percentage)
elif mode == "Compression Percentage":
    comp_percent = st.slider(
        "Compression Percentage (reduction in size)",
        min_value=0, max_value=99, value=90,
        help="90 means compressing with 90% reduction in storage size"
    )

# Image Processing Pipeline

# Only proceed if the user has uploaded a file
if uploaded_file is not None:

    # Load the uploaded image and convert to RGB (ensures 3 channels)
    image = Image.open(uploaded_file).convert("RGB")
    img_array = np.array(image)

    # Separate the RGB channels for independent SVD processing
    R = img_array[:, :, 0]  # Red channel
    G = img_array[:, :, 1]  # Green channel
    B = img_array[:, :, 2]  # Blue channel

    # Determine the Compression Rank (k)

    # If mode is Energy Percentage, compute k from the red channel's energy
    if mode == "Energy Percentage":
        k = rank_from_energy(R, percentage)

    # If mode is Compression Percentage, compute k from image dimensions
    elif mode == "Compression Percentage":
        k = rank_from_compression_percentage(R.shape, comp_percent)

    # If mode is Auto Recommendation, use 98% energy threshold with minimum k=30
    elif mode == "Auto Recommendation":
        k = max(find_optimal_rank(R, 0.98), 30)

    # Note: For Manual Rank, k was already set by the slider

    # Compress Each Channel Independently

    # Apply SVD compression to each color channel using the selected k
    R_compressed = compress_channel(R, k)
    G_compressed = compress_channel(G, k)
    B_compressed = compress_channel(B, k)

    # Stack the compressed channels back into a single RGB image
    compressed = np.stack((R_compressed, G_compressed, B_compressed), axis=2)

    # Clip pixel values to valid [0, 255] range and convert to uint8
    compressed = np.clip(compressed, 0, 255).astype(np.uint8)

    # Convert the numpy array back to a PIL Image object for display and download
    compressed_image = Image.fromarray(compressed)

    # Calculate Evaluation Metrics

    # Compute PSNR (Peak Signal-to-Noise Ratio) to measure quality
    psnr = calculate_psnr(img_array, compressed)

    # Compute theoretical compression ratio based on rank k
    ratio = compression_ratio(R.shape, k)

    # Display Original and Compressed Images Side-by-Side

    # Create two columns for side-by-side comparison
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(image, use_container_width=True)

    with col2:
        st.subheader("Compressed Image")
        st.image(compressed_image, use_container_width=True)

    # Show Compression Results

    st.markdown("---")
    st.subheader("Results")

    # Display the selected mode, rank, and computed metrics
    st.write(f"**Compression Mode:** {mode}")
    st.write(f"**Selected k:** {k}")
    st.write(f"**PSNR:** {psnr:.2f} dB")
    st.write(f"**Compression Ratio:** {ratio:.2f}:1")

    # Download Button for Compressed Image

    # Prepare the compressed image as a downloadable PNG file
    buffer = io.BytesIO()
    compressed_image.save(buffer, format="PNG")

    st.download_button(
        label="📥 Download Compressed Image",
        data=buffer.getvalue(),
        file_name="compressed_image.png",
        mime="image/png"
    )