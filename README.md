# 🖼️ Image Compression Using Singular Value Decomposition (SVD)

> A comprehensive implementation of image compression using linear algebra concepts, with an interactive Streamlit web interface.

---

## 📌 Table of Contents

- [Project Overview](#project-overview)
- [Objectives](#objectives)
- [Features](#features)
- [Mathematical Background](#mathematical-background)
- [Project Structure](#project-structure)
- [Installation & Requirements](#installation--requirements)
- [How to Run](#how-to-run)
- [How to Use the Application](#how-to-use-the-application)
- [Compression Modes Explained](#compression-modes-explained)
- [Evaluation Metrics](#evaluation-metrics)
- [Sample Output](#sample-output)
- [Educational Value](#educational-value)
- [Future Improvements](#future-improvements)
- [Author](#author)
- [License](#license)

---

## 📖 Project Overview

This project demonstrates a practical application of **Singular Value Decomposition (SVD)** — one of the most important concepts in linear algebra — for **image compression**.

Instead of storing an entire image matrix, we decompose it into three components (`U`, `Σ`, `Vᵀ`) and keep only the most significant singular values and vectors. This **low-rank approximation** drastically reduces storage requirements while preserving the essential visual information.

The project includes:
- An **interactive web application** built with [Streamlit](https://streamlit.io/)
- **Four different compression modes** for flexible rank selection
- **Real-time metrics** (PSNR and Compression Ratio)
- **Side-by-side visual comparison** of original and compressed images
- **Download capability** for the compressed result

This work was developed as part of a **Linear Algebra course** to bridge theoretical mathematics with real-world computer vision applications.

---

## 🎯 Objectives

- ✅ Read and process digital RGB images
- ✅ Apply SVD independently to each color channel (Red, Green, Blue)
- ✅ Compress images using low‑rank approximation
- ✅ Reconstruct and display the compressed image
- ✅ Evaluate quality using **Peak Signal‑to‑Noise Ratio (PSNR)**
- ✅ Measure storage efficiency using **Compression Ratio**
- ✅ Provide flexible rank selection methods:
  - Manual input
  - Energy-based (automatic)
  - Size-based (automatic)
  - Fully automatic recommendation
- ✅ Deliver an intuitive, user‑friendly interface

---

## ✨ Features

### 🔹 Core Functionality
- Upload images in **JPG, JPEG, or PNG** format
- Automatic RGB channel separation and independent processing
- SVD-based compression with adjustable rank (`k`)
- Image reconstruction and display
- One‑click download of the compressed image as PNG

### 🔹 Advanced Features

| Feature | Description |
| :------ | :---------- |
| **Manual Rank** | User directly enters the number of singular values (`k`) to keep. |
| **Energy Percentage** | User specifies what percentage of the image's total **energy (information)** to preserve. The program automatically calculates the minimum `k` needed. |
| **Compression Percentage** | User specifies the desired **reduction in file size** (e.g., 90% means the image is reduced to 10% of its original size). The program computes the corresponding `k`. |
| **Auto Recommendation** | The system intelligently suggests a suitable `k` (based on 98% energy preservation, with a minimum of 30) with **no user input required**. |
| **PSNR Calculation** | Objective quality metric comparing original and compressed images. Higher PSNR (typically > 30 dB) indicates better perceptual quality. |
| **Compression Ratio** | Quantitative measure of storage savings (e.g., 15:1 means the compressed version uses 1/15 of the original storage). |
| **Side‑by‑Side Comparison** | Original and compressed images displayed together for instant visual assessment. |

---

## 🧮 Mathematical Background

The core idea is based on the **Singular Value Decomposition** of a matrix:

\[
A = U \Sigma V^T
\]

Where:
- **\( A \)** : Original image matrix (size \( m \times n \))
- **\( U \)** : Left singular vectors (size \( m \times m \))
- **\( \Sigma \)** : Diagonal matrix of singular values, sorted in descending order (size \( m \times n \))
- **\( V^T \)** : Right singular vectors, transposed (size \( n \times n \))

For compression, we keep only the first \( k \) largest singular values and the corresponding columns of \( U \) and rows of \( V^T \). The compressed (reconstructed) image is:

\[
A_k = U_k \Sigma_k V_k^T
\]

Where \( k \ll \min(m, n) \). This gives the **best rank‑\( k \) approximation** of \( A \) in the Frobenius norm sense.

For **RGB color images**, the process is applied independently to each of the three channels, and the results are stacked back to form the final color image.

### 📊 Energy Preservation
The total "energy" of a matrix is defined as the sum of the squares of its singular values:

\[
\text{Energy} = \sum_{i=1}^{r} \sigma_i^2
\]

By keeping the first \( k \) singular values, we preserve:

\[
\text{Preserved Energy} = \frac{\sum_{i=1}^{k} \sigma_i^2}{\sum_{i=1}^{r} \sigma_i^2} \times 100\%
\]

---

## 📁 Project Structure


---

## ⚙️ Installation & Requirements

### System Requirements
- Python 3.10 or higher
- Internet connection (for downloading dependencies)

### Required Libraries

| Library | Purpose |
| :------ | :------ |
| `streamlit` | Web application framework |
| `numpy` | Numerical computations |
| `Pillow` | Image processing |
| `matplotlib` | Visualization (only for test scripts) |

### Installation Steps

1. **Clone or download** the project to your local machine.

2. **Open a terminal** in the project root directory.

3. **Install dependencies** using pip:

```bash
pip install streamlit numpy pillow matplotlib

streamlit run app.py

python test_image1.py   # Uses image1/test.jpg
python test_image2.py   # Uses image2/test.jpg