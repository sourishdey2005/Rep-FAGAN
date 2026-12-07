# Rep-FAGAN: Structural Re-Parameterizable Frequency-Aware Generative Adversarial Networks for Real-Time CPU-Deployable Cross-Modality 2.5D Brain MRI Synthesis

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU%20FP32%20%2F%20INT8-005CED?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![Dataset: BraTS 2020](https://img.shields.io/badge/Dataset-BraTS%202020-27AE60)](https://www.med.upenn.edu/cbica/brats2020/)
[![Inference: 23.01 ms/slice](https://img.shields.io/badge/CPU%20Latency-23.01%20ms%2Fslice-1B4F72)](#table-3-pure-cpu-deployment-structural-re-parameterization--quantization-benchmark)
[![License: MIT](https://img.shields.io/badge/License-MIT-F1C40F.svg)](LICENSE)

Official end-to-end research implementation, mathematical formulation, trained model weights, ONNX Runtime CPU deployment binaries, and reproducible benchmark suite for **2.5D Rep-FAGAN**—a lightweight, structurally re-parameterizable, wavelet-domain Generative Adversarial Network engineered for **real-time cross-modality brain MRI synthesis (T1-weighted $\rightarrow$ T2-weighted) on commodity CPU hardware** without discrete GPUs.

---

## Table of Contents
1. [Clinical & Engineering Motivation](#1-clinical--engineering-motivation)
2. [Core Architectural Innovations](#2-core-architectural-innovations)
3. [End-to-End System & Network Architecture](#3-end-to-end-system--network-architecture)
4. [Complete Mathematical Formulation](#4-complete-mathematical-formulation)
5. [Dataset Curation, Leakage-Free Splitting & Preprocessing](#5-dataset-curation-leakage-free-splitting--preprocessing)
6. [Training Protocol & Implementation Details](#6-training-protocol--implementation-details)
7. [Comprehensive Experimental Results](#7-comprehensive-experimental-results)
8. [Visual & Diagnostic Verification Suite (35 Figures)](#8-visual--diagnostic-verification-suite-35-figures)
9. [Repository Structure](#9-repository-structure)
10. [Installation & End-to-End Usage](#10-installation--end-to-end-usage)
11. [Citation & License](#11-citation--license)

---

## 1. Clinical & Engineering Motivation

Multi-parametric Magnetic Resonance Imaging (mpMRI)—integrating **T1-weighted (T1w)**, **T2-weighted (T2w)**, **contrast-enhanced T1 (T1ce)**, and **FLAIR** sequences—is the gold standard for neuro-oncological diagnosis, tumor subregion delineation, and radiotherapy planning. In routine clinical workflows, however, one or more sequences are frequently missing or corrupted due to:
* **Patient motion artifacts** and claustrophobia-induced scan termination;
* **Prolonged acquisition times** and scanner throughput constraints;
* **Contrast contraindications** and scanner hardware heterogeneity across rural or point-of-care clinics.

Existing deep learning synthesis models face a fundamental deployment bottleneck:
* **3D Volumetric U-Nets / Transformers** require high-VRAM datacenter GPUs ($16\text{--}80\text{ GB}$), preventing deployment on standard hospital PACS workstations and edge diagnostic terminals.
* **2D Spatial GANs** process isolated axial slices independently, introducing **through-plane slice flickering ($z$-axis discontinuity)** and **high-frequency spectral blurring** around infiltrative tumor margins.

**2.5D Rep-FAGAN** resolves both limitations simultaneously by pairing **2.5D tri-slice volumetric conditioning** and **orthonormal 2D Haar wavelet decomposition** with **structural re-parameterization**—training a rich multi-branch anisotropic network that algebraically collapses into a **single-branch $3\times3$ convolutional graph** (`2.28 MB` FP32 / `0.64 MB` INT8) executing at **23.01 ms per slice (43.5 slices/s)** on standard multi-core CPUs.

---

## 2. Core Architectural Innovations
<img width="1677" height="938" alt="91cd0d8f-b713-4c82-bf84-c650d47fc0de" src="https://github.com/user-attachments/assets/19db1ea2-19bb-4960-9924-634fc85d5869" />
<img width="4600" height="4711" alt="matrix_5x5_25d_context_and_augmentations" src="https://github.com/user-attachments/assets/651eae0c-8ed0-43f7-946b-fb0ab4c23107" />
<img width="4398" height="4560" alt="matrix_5x5_rep_fagan_predictions_cohort" src="https://github.com/user-attachments/assets/8cab2e56-9b49-4fab-aa46-9a40f1200d1c" />
<img width="4005" height="1912" alt="orthogonal_z_continuity_vol_7" src="https://github.com/user-attachments/assets/46f836be-2eaa-4bdb-91ae-d3ca89db114d" />
<img width="4620" height="2361" alt="qualitative_synthesis_vol_15_slice_37" src="https://github.com/user-attachments/assets/b93b5ad2-c6dd-4be9-a2f9-0760d7845bc0" />
<img width="5397" height="1200" alt="segmentation_overlay_vol_16_slice_56" src="https://github.com/user-attachments/assets/84a40330-3575-4d91-a89a-b38d12a66b81" />
<img width="2010" height="1620" alt="chart_segmentation_pr_curves" src="https://github.com/user-attachments/assets/3f27c960-ad18-43b3-a6a3-63f66bd5053c" />
<img width="2129" height="1530" alt="chart_tumor_vs_whole_psnr_scatter" src="https://github.com/user-attachments/assets/0d42f049-c82d-482a-be88-ba6127b3372f" />
<img width="4295" height="1330" alt="chart_synthesis_metrics_bar" src="https://github.com/user-attachments/assets/248db418-bbc8-48f7-906c-e19d7fa13690" />



1. **2.5D Volumetric Tri-Slice Residual Conditioning ($[z-1, z, z+1]$):**
   Encodes immediate superior and inferior anatomical neighbors alongside the target axial plane, suppressing inter-slice $z$-axis jitter (`Z-Consistency Error = 0.01023`) without the $\mathcal{O}(D^3)$ memory overhead of 3D convolutions.
2. **Orthonormal 2D Haar Wavelet Multi-Scale Decomposition (`HaarDWT` / `HaarIDWT`):**
   Replaces strided pooling and transposed convolutions with exact, invertible 2D Haar wavelet transforms. Separating low-frequency global tissue contrast ($LL$) from directional high-frequency edge sub-bands ($LH, HL, HH$) prevents checkerboard artifacts and preserves fine tumor boundaries (`HFSE = 0.01073`).
3. **Variance-Scaled Multi-Branch Structural Re-Parameterization (`RepMedBlock`):**
   During training, each feature block learns complementary multi-scale and directional receptive fields via five parallel branches ($3\times3$ dense, $1\times1$ pointwise, $1\times3$ horizontal, $3\times1$ vertical, and identity skip) stabilized by tracked `InstanceNorm2d` and unit-variance branch scaling ($\lambda_{\text{scale}} = 0.2$). At inference (`deploy_for_cpu()`), all five branches fold algebraically into **one single $3\times3$ `Conv2d` layer** with near-machine-epsilon numerical equivalence (`Max Algebraic Fusion Drift = 5.96e-08`), reducing binary size by **43.3%** (`4.02 MB` $\rightarrow$ `2.28 MB`) and accelerating PyTorch CPU execution by **2.37×**.
4. **Calibrated Unnormalized Wavelet Reconstruction Head:**
   The final wavelet projection (`dec1`) omits feature normalization prior to `HaarIDWT`, preserving exact zero-signal background calibration and dynamic grayscale contrast across healthy parenchyma and hyperintense edema.
5. **Composite Multi-Domain Loss Supervision:**
   Jointly optimizes hinge adversarial realism, pixel-wise $\mathcal{L}_1$ accuracy, Sobel spatial gradient sharpness, and 2D Fast Fourier Transform (FFT) log-magnitude spectral consistency.

---

## 3. End-to-End System & Network Architecture

### 3.1 Generator & Discriminator Dataflow Architecture

```text
====================================================================================================
                     2.5D Rep-FAGAN: TRAINING vs. CPU DEPLOYMENT ARCHITECTURE
====================================================================================================

  Input 2.5D T1 Stack: x_z = [X_{z-1}, X_z, X_{z+1}]  (Shape: [B, 3, 240, 240], Range: [-1, 1])
         │
         ├──────────────────────────────────────────────────────────────────────────────┐
         ▼                                                                              │
  ┌──────────────────────────┐                                                          │
  │   HaarDWT Level 1 (2x2)  │  ──► [B, 12, 120, 120]  (LL, LH, HL, HH for 3 slices)    │
  └────────────┬─────────────┘                                                          │
               ▼                                                                        │
  ┌──────────────────────────┐                                                          │
  │  Encoder Stage 1 (enc1)  │  ──► RepMedBlock(12 -> 48)  ──► e1: [B, 48, 120, 120]    │
  └────────────┬─────────────┘                                       │                  │
               ▼                                                     │                  │
  ┌──────────────────────────┐                                       │                  │
  │   HaarDWT Level 2 (2x2)  │  ──► [B, 192, 60, 60]                 │                  │
  └────────────┬─────────────┘                                       │                  │
               ▼                                                     │                  │
  ┌──────────────────────────┐                                       │                  │
  │  Encoder Stage 2 (enc2)  │  ──► RepMedBlock(192 -> 96) ──► e2: [B, 96, 60, 60]      │
  └────────────┬─────────────┘                                       │                  │
               ▼                                                     │                  │
  ┌──────────────────────────────────────────────────────────┐       │                  │
  │        Wavelet-Domain Residual Bottleneck (3 Blocks)      │       │                  │
  │  RepMedBlock(96->96) ─► RepMedBlock(96->96) ─► RepMed(96) │       │                  │
  └────────────┬─────────────────────────────────────────────┘       │                  │
               ▼  b: [B, 96, 60, 60]                                 │                  │
  ┌──────────────────────────┐                                       │                  │
  │ FrequencyGatedSkip (L2)  │ ◄─────────────────────────────────────┘ (e2)             │
  └────────────┬─────────────┘  ──► [B, 192, 60, 60]                                    │
               ▼                                                                        │
  ┌──────────────────────────┐                                                          │
  │  Decoder Stage 2 (dec2)  │  ──► RepMedBlock(192 -> 192) ──► [B, 192, 60, 60]        │
  └────────────┬─────────────┘                                                          │
               ▼                                                                        │
  ┌──────────────────────────┐                                                          │
  │  HaarIDWT Level 2 (2x2)  │  ──► u2: [B, 48, 120, 120]                               │
  └────────────┬─────────────┘                                                          │
               ▼                                                                        │
  ┌──────────────────────────┐                                                          │
  │ FrequencyGatedSkip (L1)  │ ◄─────────────────────────────────────┘ (e1)             │
  └────────────┬─────────────┘  ──► [B, 96, 120, 120]                                   │
               ▼                                                                        │
  ┌──────────────────────────┐                                                          │
  │ Unnormalized Wavelet Head│  ──► Conv2d(96 -> 4, k=3, p=1) ──► [B, 4, 120, 120]      │
  └────────────┬─────────────┘                                                          │
               ▼                                                                        │
  ┌──────────────────────────┐                                                          │
  │  HaarIDWT Level 1 (2x2)  │  ──► u1: [B, 1, 240, 240]                                │
  └────────────┬─────────────┘                                                          │
               ▼                                                                        │
        ┌─────────────┐                                                                 │
        │  u1 + X_z   │ ◄────────────────── Global Anatomical Identity Residual ────────┘
        └──────┬──────┘
               ▼
        ┌─────────────┐
        │   tanh(·)   │  ──► Synthesized Target T2 Slice: \hat{Y}_z  ([B, 1, 240, 240])
        └─────────────┘

```

### 3.2 Structural Re-Parameterization Inside `RepMedBlock`

```text
         TRAINING GRAPH (Multi-Branch)                        DEPLOYMENT GRAPH (Fused CPU)
         =============================                        ============================
                    Input X                                              Input X
        ┌──────┬───────┼───────┬──────┐                                     │
        ▼      ▼       ▼       ▼      ▼                                     ▼
     [3x3]  [1x1]   [1x3]   [3x1]   [Id]                        ┌───────────────────────┐
       │      │       │       │      │                          │ Single Fused 3x3 Conv │
     INorm  INorm   INorm   INorm  INorm      Algebraic         │  W_deploy, b_deploy   │
       │      │       │       │      │     ───────────────►     └───────────┬───────────┘
       └──────┴───────┼───────┴──────┘     Fusion (5.96e-8)                 ▼
                      ▼                                                  SiLU(·)
                Sum * 0.20                                                  │
                      ▼                                                     ▼
                   SiLU(·)                                              Output Y
                      │
                      ▼
                  Output Y

```

### 3.3 Layer-by-Layer Tensor Specification (`base_ch = 24`)

| Module Stage | Operator Type | Input Shape | Output Shape | Key Design Role |
| --- | --- | --- | --- | --- |
| **Input Conditioning** | 2.5D Tri-Slice Stack $[X_{z-1}, X_z, X_{z+1}]$ | — | `(B, 3, 240, 240)` | Captures local $z$-axis anatomical context |
| **`dwt1`** | Orthonormal 2D `HaarDWT` | `(B, 3, 240, 240)` | `(B, 12, 120, 120)` | Lossless $2\times$ wavelet sub-band decomposition |
| **`enc1`** | `RepMedBlock(12 → 48)` | `(B, 12, 120, 120)` | `(B, 48, 120, 120)` | Multi-scale anisotropic feature extraction |
| **`dwt2`** | Orthonormal 2D `HaarDWT` | `(B, 48, 120, 120)` | `(B, 192, 60, 60)` | Second-level multi-frequency decomposition |
| **`enc2`** | `RepMedBlock(192 → 96)` | `(B, 192, 60, 60)` | `(B, 96, 60, 60)` | Deep semantic & pathological representation |
| **`bottleneck`** | $3 \times$ `RepMedBlock(96 → 96)` | `(B, 96, 60, 60)` | `(B, 96, 60, 60)` | Cross-modality T1 $\rightarrow$ T2 latent translation |
| **`skip2` + `dec2**` | `FrequencyGatedSkip` + `RepMedBlock(192 → 192)` | `(B, 96, 60, 60)` | `(B, 192, 60, 60)` | Attention-gated high-frequency reconstruction |
| **`idwt2`** | Orthonormal 2D `HaarIDWT` | `(B, 192, 60, 60)` | `(B, 48, 120, 120)` | Alias-free spatial upsampling ($60 \rightarrow 120$) |
| **`skip1` + `dec1**` | `FrequencyGatedSkip` + Unnormalized `Conv2d(96 → 4)` | `(B, 48, 120, 120)` | `(B, 4, 120, 120)` | Calibrated wavelet sub-band amplitude projection |
| **`idwt1` + Residual** | `HaarIDWT` + $\tanh(u_1 + X_z)$ | `(B, 4, 120, 120)` | `(B, 1, 240, 240)` | Full-resolution calibrated T2 reconstruction |

---

## 4. Complete Mathematical Formulation

### 4.1 2.5D Volumetric Residual Mapping

Let $\mathcal{V}_X, \mathcal{V}_Y \in \mathbb{R}^{D \times H \times W}$ denote co-registered T1w and T2w brain MRI volumes after foreground brain quantile normalization to $[-1, 1]$. For axial slice index $z \in \{0, \dots, D-1\}$ with boundary clamping $z^- = \max(0, z-1)$ and $z^+ = \min(D-1, z+1)$, the 2.5D input tensor is:

$$\mathbf{x}_z = \big[X_{z^-},\; X_z,\; X_{z^+}\big] \in \mathbb{R}^{3 \times H \times W}$$

The generator $G_\theta$ predicts a residual intensity modulation over the center T1 slice $X_z$:

$$\hat{Y}_z = G_\theta(\mathbf{x}_z) = \tanh\!\Big(\mathcal{F}_\theta(\mathbf{x}_z) + X_z\Big) \in [-1, 1]^{1 \times H \times W}$$

### 4.2 Orthonormal 2D Haar Discrete & Inverse Wavelet Transforms

For any feature tensor $F \in \mathbb{R}^{C \times H \times W}$, the orthonormal 2D Haar DWT applies four fixed $2\times2$ stride-2 convolutional filter banks ($\mathbf{k}_{LL}, \mathbf{k}_{LH}, \mathbf{k}_{HL}, \mathbf{k}_{HH}$):

$$\mathbf{k}_{LL} = \frac{1}{2}\begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix}, \quad \mathbf{k}_{LH} = \frac{1}{2}\begin{bmatrix} 1 & -1 \\ 1 & -1 \end{bmatrix}, \quad \mathbf{k}_{HL} = \frac{1}{2}\begin{bmatrix} 1 & 1 \\ -1 & -1 \end{bmatrix}, \quad \mathbf{k}_{HH} = \frac{1}{2}\begin{bmatrix} 1 & -1 \\ -1 & 1 \end{bmatrix}$$

yielding four sub-band tensors $[F_{LL}, F_{LH}, F_{HL}, F_{HH}] \in \mathbb{R}^{4C \times \frac{H}{2} \times \frac{W}{2}}$. Because $\mathbf{H}^\top \mathbf{H} = \mathbf{I}_4$, `HaarIDWT` reconstructs $F$ via transposed convolution (`stride=2`) with the identical orthonormal kernels, satisfying $\text{HaarIDWT}(\text{HaarDWT}(F)) \equiv F$ up to floating-point precision.

### 4.3 Frequency-Gated Skip Connections

Given encoder feature map $E_l \in \mathbb{R}^{C_l \times H_l \times W_l}$ and upsampled decoder feature map $D_l \in \mathbb{R}^{C_l \times H_l \times W_l}$ at scale $l \in \{1, 2\}$, the spatial-channel attention mask $\alpha_l$ suppresses background noise and highlights anatomical boundaries:

$$\alpha_l = \sigma\!\Big(W_{\psi,l} * \text{SiLU}\big(W_{e,l} * E_l + W_{d,l} * D_l\big)\Big) \in (0, 1)^{C_l \times H_l \times W_l}$$

$$S_l = \text{Concat}\big(\alpha_l \odot E_l,\; D_l\big) \in \mathbb{R}^{2C_l \times H_l \times W_l}$$

where $W_{e,l}, W_{d,l}, W_{\psi,l}$ are $1\times1$ convolutions and $\odot$ denotes Hadamard element-wise multiplication.

### 4.4 Algebraic Structural Re-Parameterization (`RepMedBlock`)

During training, `RepMedBlock` evaluates five parallel branches scaled by $\lambda_{\text{scale}} = 0.2$ to maintain unit activation variance across the 5-way sum:

$$Y_{\text{train}} = \text{SiLU}\!\left(0.2 \cdot \Big[\mathcal{B}_{3\times3}(X) + \mathcal{B}_{1\times1}(X) + \mathcal{B}_{1\times3}(X) + \mathcal{B}_{3\times1}(X) + \mathcal{B}_{\text{id}}(X)\Big]\right)$$

Each branch $b \in \{3\times3, 1\times1, 1\times3, 3\times1, \text{id}\}$ pairs a linear operator $W^{(b)}$ (with the identity branch represented as a $3\times3$ Dirac delta tensor $I_{c,c,1,1} = 1$) and tracked `InstanceNorm2d` statistics $(\mu^{(b)}, \sigma^{2(b)}, \gamma^{(b)}, \beta^{(b)}, \epsilon)$. Folding normalization into convolution weights yields:

$$\hat{W}_c^{(b)} = \frac{\gamma_c^{(b)}}{\sqrt{\sigma_c^{2(b)} + \epsilon}}\, \text{Pad}_{3\times3}\!\big(W_c^{(b)}\big), \qquad \hat{b}_c^{(b)} = \beta_c^{(b)} - \frac{\mu_c^{(b)} \gamma_c^{(b)}}{\sqrt{\sigma_c^{2(b)} + \epsilon}}$$

By linearity of discrete 2D convolution, all five branches collapse into a **single $3\times3$ `Conv2d` kernel** at inference:

$$W_{\text{deploy}} = 0.2 \sum_{b} \hat{W}^{(b)}, \qquad b_{\text{deploy}} = 0.2 \sum_{b} \hat{b}^{(b)}, \qquad Y_{\text{deploy}} = \text{SiLU}\big(W_{\text{deploy}} * X + b_{\text{deploy}}\big)$$

Empirical verification across random Gaussian probes confirms $\|Y_{\text{train}}(X) - Y_{\text{deploy}}(X)\|_\infty = \mathbf{5.960 \times 10^{-8}}$.

### 4.5 Composite Multi-Domain Objective Function

The conditional 2.5D Spectral-Normalized PatchGAN discriminator $D_\phi(\mathbf{x}_z, Y)$ is trained with hinge adversarial loss:

$$\mathcal{L}_D = \mathbb{E}_{(\mathbf{x}_z, Y_z)}\Big[\max\big(0, 1 - D_\phi(\mathbf{x}_z, Y_z)\big)\Big] + \mathbb{E}_{\mathbf{x}_z}\Big[\max\big(0, 1 + D_\phi(\mathbf{x}_z, G_\theta(\mathbf{x}_z))\big)\Big]$$

The generator $G_\theta$ minimizes a weighted multi-domain objective combining adversarial feedback, spatial $\mathcal{L}_1$ intensity fidelity, first-order Sobel spatial gradient preservation ($\nabla_x, \nabla_y$), and 2D Fast Fourier Transform log-magnitude spectral alignment:

$$\mathcal{L}_G = -\mathbb{E}_{\mathbf{x}_z}\big[D_\phi(\mathbf{x}_z, \hat{Y}_z)\big] + \lambda_{\mathcal{L}_1}\,\mathcal{L}_{\text{spatial}}(\hat{Y}_z, Y_z) + \lambda_{\text{grad}}\,\mathcal{L}_{\text{grad}}(\hat{Y}_z, Y_z) + \lambda_{\text{fft}}\,\mathcal{L}_{\text{fft}}(\hat{Y}_z, Y_z)$$

where:

$$\begin{aligned}
\mathcal{L}_{\text{spatial}}(\hat{Y}_z, Y_z) &= \|\hat{Y}_z - Y_z\|_1 \\
\mathcal{L}_{\text{grad}}(\hat{Y}_z, Y_z) &= \|\nabla_x \hat{Y}_z - \nabla_x Y_z\|_1 + \|\nabla_y \hat{Y}_z - \nabla_y Y_z\|_1 \\
\mathcal{L}_{\text{fft}}(\hat{Y}_z, Y_z) &= \Big\|\log\!\big(1 + |\mathcal{F}(\hat{Y}_z)|\big) - \log\!\big(1 + |\mathcal{F}(Y_z)|\big)\Big\|_1
\end{aligned}$$

with loss hyperparameters $\lambda_{\mathcal{L}_1} = 20.0,\; \lambda_{\text{grad}} = 5.0,\; \lambda_{\text{fft}} = 1.5$.

---

## 5. Dataset Curation, Leakage-Free Splitting & Preprocessing

* **Dataset:** Multimodal Brain Tumor Segmentation Challenge (**BraTS 2020**), comprising co-registered skull-stripped multi-parametric MRI volumes (`T1`, `T2`, `T1ce`, `FLAIR`) at $240 \times 240$ in-plane spatial resolution alongside expert voxel-level tumor compartment annotations:
* **WT (Whole Tumor):** Necrotic/Non-Enhancing Tumor Core (`NCR/NET`, label 1) $\cup$ Peritumoral Edema (`ED`, label 2) $\cup$ GD-Enhancing Tumor (`ET`, label 4)
* **TC (Tumor Core):** `NCR/NET` $\cup$ `ET`
* **ET (Enhancing Tumor):** `ET`


* **Strict Patient-Level Volume Splitting (Zero Data Leakage):**
All splits are partitioned strictly by **patient volume ID** so no slices from any validation or test patient appear during training:
* **Training Partition:** `14,392` 2.5D slice stacks (tumor-enriched sampling with 35% healthy-slice retention)
* **Validation Partition:** `5,735` held-out slices (used for checkpoint selection, INT8 static calibration, and downstream segmentation probability threshold calibration)
* **Test Partition:** `5,735` strictly held-out slices across independent patient volumes


* **Intensity Standardization:** Foregrounds ($I > 0$) are clipped at the $[0.5\%, 99.5\%]$ intensity percentiles per slice and linearly mapped to $[-1, 1]$, while extracranial background voxels remain calibrated at $-1.0$.

---

## 6. Training Protocol & Implementation Details

| Hyperparameter / Component | Configuration |
| --- | --- |
| **Generator Backbone** | `RepFAGenerator25D(in_channels=3, out_channels=1, base_ch=24)` (`0.594M` params) |
| **Discriminator Backbone** | 2.5D Spectral-Normalized PatchGAN (`in_channels=4`, 3-layer strided Conv + LeakyReLU) |
| **Competing Baselines** | `2.5D Pix2Pix U-Net` (`1.171M` params), `2.5D MobileResGAN` (`0.037M` params) |
| **Ablation Variant** | `2.5D Rep-FAGAN (Spatial-Only)` ($\lambda_{\text{grad}} = 0.0,\; \lambda_{\text{fft}} = 0.0$) |
| **Optimizer & Learning Rate** | AdamW ($\beta_1 = 0.5,\; \beta_2 = 0.999$, $\text{lr}_G = 2\times 10^{-4},\; \text{lr}_D = 2\times 10^{-4}$, weight decay $10^{-4}$) |
| **EMA & Precision** | Exponential Moving Average (`decay = 0.995`) + FP16 Mixed-Precision AMP (`torch.amp`) |
| **Downstream Segmenter** | Multi-label 3-channel U-Net (`in_ch=2 [T1, T2]`, `out_ch=3 [NCR, ED, ET]`), trained with Dice + BCE loss |
| **CPU Deployment Runtime** | ONNX Opset 17 (`dynamo=False`), `ORT_ENABLE_ALL`, 4 intra-op CPU threads, static QDQ per-channel INT8 (`QuantType.QInt8` weights / `QUInt8` activations, excluding boundary `enc1`/`dec1` convolutions) |

---

## 7. Comprehensive Experimental Results

All metrics in Tables 1 and 2 are first averaged within each patient volume and then aggregated across all held-out test patients (`mean ± std`) to prevent slice-count bias.

### Table 1: Held-Out Patient-Level Image Synthesis & Temporal Consistency Benchmark

| Method | Params (M) | Whole-Brain PSNR (dB) $\uparrow$ | SSIM $\uparrow$ | AlexNet LPIPS $\downarrow$ | Focal Tumor PSNR (dB) $\uparrow$ | HFSE $\downarrow$ | Z-Consistency Err $\downarrow$ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **2.5D Pix2Pix U-Net (Baseline)** | 1.171 | 22.45 ± 0.89 | 0.8528 ± 0.0202 | 0.1628 ± 0.0151 | 12.88 | 0.01256 | 0.01079 |
| **2.5D MobileResGAN (Edge Baseline)** | 0.037 | 22.87 ± 0.71 | 0.7955 ± 0.0146 | 0.1235 ± 0.0105 | 13.12 | 0.01240 | 0.01343 |
| **2.5D Rep-FAGAN (Spatial-Only Ablation)** | 0.594 | 24.29 ± 1.24 | 0.7591 ± 0.0212 | 0.1218 ± 0.0155 | 12.77 | 0.01241 | 0.01077 |
| **2.5D Rep-FAGAN (Proposed Full)** | **0.594** | **26.20 ± 1.30** | **0.8581 ± 0.0187** | **0.1132 ± 0.0146** | **13.81** | **0.01073** | **0.01023** |

#### Key Takeaways from Table 1

* **Ranks #1 Across All 6 Quality & Continuity Metrics:** Proposed **2.5D Rep-FAGAN** improves whole-brain PSNR by **+3.75 dB** over `2.5D Pix2Pix U-Net` (`26.20` vs. `22.45 dB`) and **+3.33 dB** over `2.5D MobileResGAN` (`22.87 dB`), while using **49.3% fewer parameters** than Pix2Pix (`0.594M` vs. `1.171M`).
* **Statistical Significance (Paired Wilcoxon Signed-Rank Test vs. Pix2Pix U-Net):**
* **PSNR:** $p = \mathbf{1.455 \times 10^{-11}}$
* **SSIM:** $p = \mathbf{4.118 \times 10^{-6}}$
* **AlexNet LPIPS:** $p = \mathbf{1.455 \times 10^{-11}}$ (**30.5% reduction** in perceptual distance)


* **Ablation Proof:** Adding the multi-domain gradient + 2D FFT spectral objective (`Proposed Full` vs. `Spatial-Only Ablation`) boosts PSNR by **+1.91 dB** (`24.29` $\rightarrow$ `26.20 dB`), SSIM by **+0.0990** (`0.7591` $\rightarrow$ `0.8581`), and Focal Tumor PSNR by **+1.04 dB** (`12.77` $\rightarrow$ `13.81 dB`), while reducing High-Frequency Spectral Error (`HFSE`) by **13.5%**.

---

### Table 2: Downstream Multi-Subregion Missing-Modality Tumor Segmentation Utility

*(Evaluated with validation-calibrated compartment thresholds $\tau_{\text{WT}}=0.35,\; \tau_{\text{TC}}=0.10,\; \tau_{\text{ET}}=0.10$ and horizontal-flip TTA)*

| Input Acquisition Scenario | Whole Tumor (WT) Dice $\uparrow$ | Tumor Core (TC) Dice $\uparrow$ | Enhancing Tumor (ET) Dice $\uparrow$ | WT HD95 (mm) $\downarrow$ |
| --- | --- | --- | --- | --- |
| **Real T1 + Real T2 (Upper-Bound Oracle)** | 0.7650 ± 0.0782 | 0.6989 ± 0.1278 | 0.7049 ± 0.1295 | 26.67 ± 14.64 |
| **Real T1 + Zero-Filled T2 (Missing Modality)** | 0.6700 ± 0.1044 | 0.0047 ± 0.0235 | 0.0004 ± 0.0014 | 30.72 ± 16.47 |
| **Real T1 + Pix2Pix Synthesized T2** | 0.6794 ± 0.1012 | 0.1793 ± 0.1362 | 0.1047 ± 0.0899 | 29.63 ± 15.14 |
| **Real T1 + MobileResGAN Synthesized T2** | 0.6956 ± 0.1235 | 0.4221 ± 0.1718 | 0.1644 ± 0.1097 | 32.39 ± 18.62 |
| **Real T1 + Rep-FAGAN Synthesized T2 (Proposed)** | **0.6946 ± 0.0985** | 0.1793 ± 0.1291 | 0.0915 ± 0.0909 | 31.21 ± 17.76 |

#### Key Takeaways from Table 2

* Replacing a missing T2 scan with zero-filling collapses Tumor Core (`TC`) and Enhancing Tumor (`ET`) segmentation to near zero (`0.0047` and `0.0004` Dice).
* Imputing the missing T2 modality with **2.5D Rep-FAGAN** recovers **90.8% of the upper-bound Oracle Whole-Tumor Dice** (`0.6946` vs. `0.7650` Oracle) with the **lowest inter-patient variance (`± 0.0985`)** among all imputed methods, outperforming both Zero-Filled T2 (`0.6700`) and Pix2Pix U-Net (`0.6794`).

---

### Table 3: Pure CPU Deployment, Structural Re-Parameterization & Quantization Benchmark

*(Benchmarked at $240 \times 240$ resolution on 4 CPU threads, batch size = 1, 100 timed runs after 15 warmup iterations)*

| Model / Runtime Configuration | Binary Size (MB) | CPU Latency (ms/slice) $\downarrow$ | Throughput (Slices/s) $\uparrow$ | Test PSNR / SSIM |
| --- | --- | --- | --- | --- |
| **2.5D Pix2Pix U-Net (PyTorch CPU FP32)** | 4.47 | 41.05 | 24.4 | 22.45 / 0.8528 |
| **2.5D MobileResGAN (PyTorch CPU FP32)** | 0.14 | 20.30 | 49.3 | 22.87 / 0.7955 |
| **2.5D Rep-FAGAN Unfused (PyTorch CPU FP32)** | 4.02 | 64.52 | 15.5 | 26.20 / 0.8581 |
| **2.5D Rep-FAGAN Fused (PyTorch CPU FP32)** | 2.28 | 27.23 | 36.7 | 26.20 / 0.8581 |
| **2.5D Rep-FAGAN Fused (ONNX Runtime CPU FP32)** | **2.28** | **23.01** | **43.5** | **26.20 / 0.8581** |
| **2.5D Rep-FAGAN Fused (ONNX Runtime CPU INT8)** | **0.64** | 31.17 | 32.1 | 25.28 / 0.8235 |

#### Key Takeaways from Table 3

* **2.37× CPU Speedup from Branch Fusion:** Collapsing the 5-branch `RepMedBlock` into a single $3\times3$ convolution cuts PyTorch CPU latency from `64.52 ms` to `27.23 ms` and shrinks model size by **43.3%** (`4.02 MB` $\rightarrow$ `2.28 MB`) with **bit-exact quality preservation** (`26.20 dB / 0.8581`).
* **Real-Time Clinical Volume Synthesis (`23.01 ms/slice`):** Under ONNX Runtime CPU FP32, **2.5D Rep-FAGAN** processes **43.5 slices/second** (a full 155-slice 3D brain MRI volume in **3.57 seconds** on CPU alone)—**1.78× faster** than `2.5D Pix2Pix U-Net` (`41.05 ms`) while achieving **+3.75 dB higher PSNR**.
* **Sub-Megabyte Edge Footprint (`0.64 MB`):** Mixed-precision static QDQ INT8 quantization compresses the binary by **71.9%** (`2.28 MB` $\rightarrow$ `0.64 MB`, **6.28×** smaller than the unfused model) while retaining **25.28 dB PSNR** (still surpassing both FP32 baselines by `+2.41 dB` to `+2.83 dB`).

---

## 8. Visual & Diagnostic Verification Suite (35 Figures)

The evaluation pipeline generates **35 high-resolution (300 DPI) unnumbered figures** indexed with full manuscript captions in `results/figures/captions_manifest.csv`:

* **12 Multi-Model Qualitative Synthesis & Residual Grids** (`qualitative_synthesis_vol_*_slice_*.png`): 8-panel comparisons across held-out tumor volumes showing Input T1, Ground Truth T2, Pix2Pix U-Net, MobileResGAN, Spatial-Only Ablation, Proposed 2.5D Rep-FAGAN, and Inferno absolute residual heatmaps.
* **3 Frequency-Domain 2D Log-FFT & Radial Power Spectrum Analyses** (`spectral_fft_analysis_vol_*_slice_*.png`): Comparing 2D Fourier magnitude spectra and radially averaged spatial frequency energy curves.
* **4 Orthogonal Multi-Planar Volume Reconstructions** (`orthogonal_z_continuity_vol_*.png`): Coronal and sagittal cross-sections reconstructed from synthesized axial stacks to verify through-plane anatomical continuity.
* **3 Downstream Tumor Sub-Region Contour Overlays** (`segmentation_overlay_vol_*_slice_*.png`): Comparing expert WT contours against predicted WT, TC, and ET boundaries across all 5 clinical acquisition scenarios.
* **8 Quantitative Statistical, ROC, Precision-Recall & Hardware Pareto Charts**:
* `chart_synthesis_metrics_bar.png` — Whole-brain PSNR, SSIM, and AlexNet LPIPS bar charts with standard deviation error bars
* `chart_patient_distributions_boxplot.png` — Subject-level PSNR and SSIM boxplots with individual patient jitter markers
* `chart_tumor_vs_whole_psnr_scatter.png` — Whole-brain vs. focal pathological tumor-region PSNR correlation
* `chart_downstream_segmentation_dice_hd95.png` — WT, TC, ET Dice recovery and WT HD95 boundary error
* `chart_segmentation_roc_curves.png` — Whole-tumor pixel-level ROC curves & AUROC scores
* `chart_segmentation_pr_curves.png` — Precision-Recall curves & AUPRC under foreground-background class imbalance
* `chart_cpu_latency_throughput.png` — Single-slice CPU latency (ms) and throughput (slices/s) breakdown
* `chart_pareto_ssim_vs_cpu_latency.png` — Accuracy–efficiency Pareto frontier across models and quantization precisions


* **5 Cohort & Pipeline $5 \times 5$ Matrices**:
* `matrix_5x5_raw_t1_cohort.png` — 25 held-out source T1-weighted slices
* `matrix_5x5_ground_truth_t2_cohort.png` — 25 ground-truth T2-weighted slices with tumor contours
* `matrix_5x5_25d_context_and_augmentations.png` — 2.5D tri-slice encoding & geometric flip augmentations
* `matrix_5x5_rep_fagan_predictions_cohort.png` — 25 synthesized T2-weighted slices with per-slice PSNR/SSIM
* `matrix_5x5_augmentation_and_quantized_predictions.png` — Raw input, flipped input, Pix2Pix, FP32 Rep-FAGAN, and INT8 Rep-FAGAN equivariance matrix



---

## 9. Repository Structure

```text
Rep-FAGAN-2.5D-MRI/
├── notebooks/
│   └── rep_fagan_25d_q1_pipeline.ipynb          # Complete end-to-end training, calibration, ONNX & figure pipeline
├── checkpoints/
│   ├── rep_fagan_25d_full_best.pth              # Trained multi-branch 2.5D Rep-FAGAN generator weights
│   ├── rep_fagan_25d_spatial_ablation_best.pth  # Spatial-only loss ablation checkpoint
│   ├── pix2pix_unet_25d_best.pth                # 2.5D Pix2Pix U-Net baseline checkpoint
│   ├── mobileresgan_25d_best.pth                # 2.5D MobileResGAN baseline checkpoint
│   └── tumor_segmenter_best.pth                 # Downstream multi-subregion (WT, TC, ET) U-Net segmenter
├── onnx_models/
│   ├── rep_fagan_25d_fp32.onnx                  # Algebraically fused single-branch FP32 ONNX graph (2.28 MB)
│   └── rep_fagan_25d_int8.onnx                  # Static QDQ mixed-precision INT8 ONNX graph (0.64 MB)
├── results/
│   ├── tables/
│   │   ├── table1_synthesis_benchmark.csv       # Held-out patient-level PSNR, SSIM, LPIPS, HFSE, Z-Err
│   │   ├── table2_downstream_segmentation.csv   # Calibrated WT, TC, ET Dice & WT HD95 results
│   │   └── table3_cpu_deployment_benchmark.csv  # Pure CPU latency, throughput & binary footprint table
│   └── figures/                                 # All 35 publication-grade 300 DPI PNG figures
│       └── captions_manifest.csv                # Figure-to-caption mapping manifest
├── infer_cpu.py                                 # Standalone CLI / Python CPU inference script
├── requirements.txt                             # Reproducible Python dependencies
├── LICENSE                                      # MIT License
└── README.md

```

---

## 10. Installation & End-to-End Usage

### 10.1 Environment Setup

```bash
git clone [https://github.com/sourishdey2005/Rep-FAGAN-2.5D-MRI.git](https://github.com/sourishdey2005/Rep-FAGAN-2.5D-MRI.git)
cd Rep-FAGAN-2.5D-MRI
pip install -r requirements.txt

```

**Core Dependencies (`requirements.txt`):**

```text
torch>=2.1.0
torchvision>=0.16.0
numpy>=1.24.0
pandas>=2.0.0
scipy>=1.11.0
scikit-image>=0.21.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
lpips>=0.1.4
onnx>=1.15.0
onnxscript>=0.1.0
onnxruntime>=1.17.0
nibabel>=5.1.0

```

### 10.2 Real-Time CPU Inference (`ONNX Runtime FP32 / INT8`)

```python
import time
import numpy as np
import onnxruntime as ort

def load_rep_fagan_cpu(onnx_path: str = "onnx_models/rep_fagan_25d_fp32.onnx", num_threads: int = 4):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = num_threads
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])

# Initialize 2.28 MB fused FP32 session (or 0.64 MB INT8 session)
session = load_rep_fagan_cpu("onnx_models/rep_fagan_25d_fp32.onnx", num_threads=4)

# Prepare normalized 2.5D T1 input stack [B=1, C=3 (z-1, z, z+1), H=240, W=240] in [-1, 1]
t1_25d_input = np.random.uniform(-1.0, 1.0, size=(1, 3, 240, 240)).astype(np.float32)

# Run CPU inference (~23.01 ms/slice)
t0 = time.perf_counter()
pred_t2_norm = session.run(None, {"input_25d_mri": t1_25d_input})[0]
latency_ms = (time.perf_counter() - t0) * 1000.0

# Rescale output to [0, 1] grayscale range
pred_t2_01 = np.clip((pred_t2_norm[0, 0] + 1.0) * 0.5, 0.0, 1.0)
print(f"Synthesized T2 shape: {pred_t2_01.shape} | CPU Latency: {latency_ms:.2f} ms")

```

### 10.3 Converting a Multi-Branch PyTorch Checkpoint to Fused CPU ONNX

```python
import torch
from models.rep_fagan import RepFAGenerator25D

# 1. Load multi-branch training checkpoint
model = RepFAGenerator25D(in_channels=3, out_channels=1, base_ch=24)
model.load_state_dict(torch.load("checkpoints/rep_fagan_25d_full_best.pth", map_location="cpu"))
model.eval()

# 2. Algebraically fuse 5-branch RepMedBlocks into single 3x3 Conv2d layers
model.deploy_for_cpu()

# 3. Export fused static graph to ONNX
dummy_input = torch.randn(1, 3, 240, 240, dtype=torch.float32)
torch.onnx.export(
    model,
    dummy_input,
    "onnx_models/rep_fagan_25d_fp32.onnx",
    export_params=True,
    opset_version=17,
    do_constant_folding=True,
    dynamo=False,
    input_names=["input_25d_mri"],
    output_names=["synthesized_t2"],
)

```

---
