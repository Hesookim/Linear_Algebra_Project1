# Image Compression Using Singular Value Decomposition (SVD)

## Project Overview

This project demonstrates how **Singular Value Decomposition (SVD)** can be used for image compression using concepts from **Linear Algebra**.

Instead of storing the full image matrix, the image is approximated using a limited number of singular values. This significantly reduces storage requirements while preserving most of the visual information.

The project was developed as part of a **Linear Algebra course** to illustrate a practical application of matrix decomposition in image processing.

---

# Objectives

The objectives of this project are:

- Read and process digital images.
- Apply Singular Value Decomposition (SVD).
- Compress images using low-rank approximation.
- Compare original and reconstructed images.
- Measure reconstruction quality.
- Analyze compression performance.

---

# Project Structure

```
Project1
│
├── app.py
├── svd_compression.py
├── metrics.py
├── README.md
│
├── images/
│   ├── original.jpg
│   └── compressed.jpg
│
└── outputs/
```

---

# Features

## Core Features

- Image loading
- RGB image processing
- Singular Value Decomposition
- Low-rank image reconstruction
- Compressed image generation

---

## Advanced Features

### Adaptive Rank Selection

Instead of manually selecting the compression rank, the algorithm automatically estimates an appropriate rank based on the image characteristics.

This provides a good balance between image quality and compression ratio.

---

### PSNR Calculation

The Peak Signal-to-Noise Ratio (PSNR) is calculated to evaluate the similarity between the original image and the compressed image.

Higher PSNR values indicate better reconstruction quality.

---

### Compression Ratio

The project calculates the compression ratio between the original image representation and the compressed SVD representation.

This allows quantitative evaluation of storage savings.

---

### Image Quality Evaluation

The program compares

- Original image
- Compressed image

while reporting numerical quality metrics.

---

# Mathematical Background

The implementation is based on Singular Value Decomposition

\[
A = U \Sigma V^T
\]

where

- **A** is the original image matrix.
- **U** contains the left singular vectors.
- **Σ** contains the singular values.
- **Vᵀ** contains the right singular vectors.

For compression, only the largest **k** singular values are retained.

The reconstructed image is

\[
A_k = U_k \Sigma_k V_k^T
\]

where

\(k\) is much smaller than the original matrix dimension.

---

# Evaluation Metrics

## Peak Signal-to-Noise Ratio (PSNR)

PSNR measures the reconstruction quality of the compressed image.

Higher values indicate better image quality.

---

## Compression Ratio

Compression Ratio is computed to evaluate storage efficiency.

Higher ratios indicate greater compression.

---

# Requirements

Python 3.10+

Required libraries

```
numpy
opencv-python
matplotlib
```

Install dependencies

```bash
pip install numpy matplotlib opencv-python
```

---

# Running the Project

Run the project using

```bash
python app.py
```

The program will

- Load the input image
- Compute SVD
- Automatically choose a suitable rank
- Reconstruct the compressed image
- Compute PSNR
- Compute Compression Ratio
- Save the compressed image

---

# Sample Output

Example console output

```
Original image shape:
(1753, 736, 3)

Recommended Rank = 10

PSNR : 21.87 dB

Compression Ratio : 10.36 : 1

Compressed image saved successfully.
```

---

# Educational Concepts

This project demonstrates practical applications of

- Matrix Decomposition
- Singular Value Decomposition
- Rank Approximation
- Linear Algebra
- Image Compression
- Numerical Computing

---

# Possible Future Improvements

Possible extensions include

- Automatic rank optimization based on target PSNR
- Interactive rank selection
- Grayscale image mode
- Video compression using SVD
- Comparison with JPEG compression
- SSIM quality metric
- Compression time analysis

---

# Author

**Minoo**

Bachelor of Computer Engineering

Linear Algebra Course Project

2026