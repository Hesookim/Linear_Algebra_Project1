import streamlit as st
from PIL import Image
import numpy as np
import io

from svd_compression import (
    compress_channel,
    rank_from_energy,
    find_optimal_rank
)

from metrics import (
    calculate_psnr,
    compression_ratio
)

# -----------------------------
# Title
# -----------------------------

st.set_page_config(page_title="SVD Image Compression", layout="wide")

st.title("🖼 Image Compression using Singular Value Decomposition (SVD)")
st.write("Linear Algebra Project")

# -----------------------------
# Upload image
# -----------------------------

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"],
    key="image_upload"
)

# -----------------------------
# Compression Mode
# -----------------------------

mode = st.radio(
    "Compression Mode",
    (
        "Manual Rank",
        "Energy Percentage",
        "Auto Recommendation"
    ),
    key="compression_mode"
)

k = None

if mode == "Manual Rank":

    k = st.slider(
        "Select k",
        min_value=1,
        max_value=200,
        value=50
    )

elif mode == "Energy Percentage":

    percentage = st.slider(
        "Energy Percentage",
        min_value=80,
        max_value=100,
        value=95
    )

# -----------------------------
# Process image
# -----------------------------

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    img_array = np.array(image)

    R = img_array[:, :, 0]
    G = img_array[:, :, 1]
    B = img_array[:, :, 2]

    # -----------------------------
    # Determine k
    # -----------------------------

    if mode == "Energy Percentage":

        k = rank_from_energy(R, percentage)

    elif mode == "Auto Recommendation":

        k = max(
            find_optimal_rank(R, 0.98),
            30
        )

    # -----------------------------
    # Compress channels
    # -----------------------------

    R_compressed = compress_channel(R, k)
    G_compressed = compress_channel(G, k)
    B_compressed = compress_channel(B, k)

    compressed = np.stack(
        (
            R_compressed,
            G_compressed,
            B_compressed
        ),
        axis=2
    )

    compressed = np.clip(
        compressed,
        0,
        255
    ).astype(np.uint8)

    compressed_image = Image.fromarray(compressed)

    # -----------------------------
    # Metrics
    # -----------------------------

    psnr = calculate_psnr(
        img_array,
        compressed
    )

    ratio = compression_ratio(
        R.shape,
        k
    )

    # -----------------------------
    # Show Images
    # -----------------------------

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(
            image,
            use_container_width=True
        )

    with col2:
        st.subheader("Compressed Image")
        st.image(
            compressed_image,
            use_container_width=True
        )

    # -----------------------------
    # Results
    # -----------------------------

    st.markdown("---")

    st.subheader("Results")

    st.write(f"**Compression Mode:** {mode}")

    st.write(f"**Selected k:** {k}")

    st.write(f"**PSNR:** {psnr:.2f} dB")

    st.write(f"**Compression Ratio:** {ratio:.2f}:1")

    # -----------------------------
    # Download
    # -----------------------------

    buffer = io.BytesIO()

    compressed_image.save(
        buffer,
        format="PNG"
    )

    st.download_button(
        label="📥 Download Compressed Image",
        data=buffer.getvalue(),
        file_name="compressed_image.png",
        mime="image/png"
    )