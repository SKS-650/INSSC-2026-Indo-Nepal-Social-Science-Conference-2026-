<div align="center">

# 🧠 AI-Generated Image Detection
### *A Deep Learning Framework for Visual Misinformation Analysis on Social Media*

<br>

[![Conference](https://img.shields.io/badge/🏛️_Conference-INSSC_2026-1a73e8?style=for-the-badge)](https://inssc2026.org)
[![Status](https://img.shields.io/badge/✅_Status-Completed-27ae60?style=for-the-badge)](#)
[![Python](https://img.shields.io/badge/Python-3.11.9-f7c948?style=for-the-badge&logo=python&logoColor=black)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0+cu124-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![GPU](https://img.shields.io/badge/⚡_GPU-NVIDIA_RTX_3050-76b900?style=for-the-badge&logo=nvidia&logoColor=white)](#)
[![NCIT](https://img.shields.io/badge/🎓_NCIT-Lalitpur,_Nepal-8e44ad?style=for-the-badge)](#)

<br>

> **"Can a machine reliably tell a real photo from an AI-generated one — even after WhatsApp compression?"**
> We trained three CNN architectures on 120,000 images and found the answer: **98.61% accuracy**.

<br>

```
🧠 Deep Learning  ·  📸 120,000 Images  ·  🤖 3 CNN Models  ·  🌐 10 Degradation Tests  ·  🔥 Grad-CAM
```

</div>

---

## 📌 Table of Contents

<table>
<tr>
<td width="50%">

**📖 Project Info**
- [🏛️ Conference Details](#️-conference-details)
- [👨‍💻 Authors & Institution](#-authors--institution)
- [🎯 Project Overview](#-project-overview)
- [🔍 Research Problem](#-research-problem)
- [❓ Research Questions & Objectives](#-research-questions--objectives)

**📊 Data & Methods**
- [📊 Dataset — CIFAKE](#-dataset--cifake)
- [🏗️ System Architecture](#️-system-architecture)
- [🤖 Deep Learning Models](#-deep-learning-models)
- [⚙️ Training Configuration](#️-training-configuration)

</td>
<td width="50%">

**📈 Results**
- [📈 Experimental Results](#-experimental-results)
- [🌐 Social Media Robustness](#-social-media-degradation-analysis)
- [🔥 Grad-CAM Explainability](#-grad-cam-explainability)
- [🖼️ Visualizations](#️-visualizations)

**🚀 Everything Else**
- [🏆 Key Findings & Conclusions](#-key-findings--conclusions)
- [🛠️ Technology Stack](#️-technology-stack)
- [📁 Project Structure](#-project-structure)
- [🚀 How to Reproduce](#-how-to-reproduce)
- [📝 Paper & Citation](#-paper--citation)
- [🗺️ Research Journey](#️-research-journey)

</td>
</tr>
</table>

---

## 🏛️ Conference Details

```
╔══════════════════════════════════════════════════════════════════════╗
║        🌏  INDO–NEPAL SOCIAL SCIENCE CONFERENCE 2026  🌏            ║
║                        ( INSSC 2026 )                               ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║
║  📌 Theme   :  From Interdisciplinary Sciences to Engineering        ║
║                and Management                                        ║
║  📅 Dates   :  18 – 20 December 2026                                ║
║  📍 Venue   :  Advanced College of Engineering and Management        ║
║                (ACEM), Kathmandu, Nepal                              ║
║  🌐 Mode    :  Hybrid  (Online + Offline)                            ║
║                                                                      ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║
║  🏫 Organiser      :  ACEM, Kathmandu  (Tribhuvan University)        ║
║  🤝 Knowledge      :  Dept. of Business Administration,              ║
║     Partner          Assam University, Silchar, India               ║
║                                                                      ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║
║  📂 Theme 5  :  Technology, Engineering, Economy & Social Impact     ║
║                (AI, Cyber Security, Smart Societies)                ║
║  📂 Theme 7  :  Literature, Culture, Identity                        ║
║                (Deepfakes, Challenge of Truth)                      ║
║                                                                      ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║
║  📐 Format  :  IEEE Citation · Times New Roman 12pt · 1.5 spacing    ║
║  📏 Length  :  Min 5 pages / 2,500 words  (Applied Sciences)         ║
║  📄 Actual  :  ~4,800 words · 8 sections · 5 tables · 6 figures      ║
║                                                                      ║
╚══════════════════════════════════════════════════════════════════════╝
```

### 📅 Important Dates

| 📌 Event | 🗓️ Date |
|:---|:---|
| Abstract Submission Deadline | November 30, 2026 |
| Full Paper Submission Window | December 1 – 5, 2026 |
| Review & Revision Period | December 3 – 4, 2026 |
| Acceptance Notification | December 5, 2026 |
| Registration Deadline (Nepal) | December 7, 2026 |
| 🎉 **Conference Days** | **December 18 – 20, 2026** |

---

## 👨‍💻 Authors & Institution

<div align="center">

| 👤 Author | 📧 Email | 🎓 Role |
|:---:|:---:|:---:|
| **Shyam Kishor Sah** ⭐ | shyam.231339@ncit.edu.np | Lead Researcher & Developer |
| **Pandit Dhananjay** | pandit.231328@ncit.edu.np | Experimentation & Analysis |
| **Nitika K. Yadav** | nitika.231325@ncit.edu.np | Literature Review & Methodology |
| **Amit K. Shrivastava** | amit.shrivastava@ncit.edu.np | Faculty Supervisor |

</div>

```
╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║   🏛️  Nepal College of Information Technology (NCIT)        ║
║                                                              ║
║   📍 Location    :  Balkumari, Lalitpur, Nepal               ║
║   🎓 Department  :  Computer Engineering (B.E.)              ║
║   🌐 Affiliation :  Pokhara University                       ║
║   📅 Research    :  2026                                     ║
║   🌐 Website     :  ncit.edu.np                              ║
║   🏆 Event       :  INSSC 2026 Conference Paper              ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
```

---

## 🎯 Project Overview

> 🤖 Generative AI tools — Stable Diffusion, DALL·E, Midjourney — now produce images indistinguishable from real photographs. This research builds and evaluates a **deep learning detection framework** using transfer learning to flag AI-generated images before they spread as visual misinformation on social media.

<div align="center">

```
┌──────────────────────────────────────────────────────────────────┐
│                     RESEARCH AT A GLANCE                         │
├─────────────────────────┬────────────────────────────────────────┤
│  📦 Dataset             │  CIFAKE — 120,000 images (CC0)         │
│  🤖 Models Compared     │  MobileNetV3 · EfficientNet-B0 · ResNet-50 │
│  🏆 Best Model          │  EfficientNet-B0  (98.61% accuracy)    │
│  📊 Metrics Tracked     │  Accuracy · Precision · Recall · F1 · AUC │
│  🌐 Robustness Tests    │  10 social media degradation conditions │
│  🔥 Explainability      │  Grad-CAM visual heatmaps              │
│  🏫 Institution         │  NCIT, Lalitpur, Nepal                  │
└─────────────────────────┴────────────────────────────────────────┘
```

</div>

### 🔑 Key Contributions

| # | 🏅 Contribution |
|:---:|:---|
| 1 | 📊 Comparative evaluation of **MobileNetV3**, **EfficientNet-B0**, and **ResNet-50** via ImageNet transfer learning |
| 2 | 🌐 Systematic **robustness analysis** under **10 social media degradation conditions** (JPEG, blur, resize, noise) |
| 3 | 🔥 **Grad-CAM** visual explanations revealing exactly what each model focuses on |
| 4 | 🔁 Fully reproducible framework using the publicly available **CIFAKE** dataset (CC0 license) |

---

## 🔍 Research Problem

```
┌──────────────────────────────────────────────────────────────────────┐
│                      ⚠️  THE GROWING THREAT                          │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│   🎨 Generative AI Tools          📱 Social Media Platforms          │
│   ┌──────────────────┐            ┌───────────────────────┐         │
│   │  Stable Diffusion│            │  📘 Facebook           │         │
│   │  DALL·E          │──fake imgs▶│  💬 WhatsApp           │──▶ 💥 HARM │
│   │  Midjourney      │            │  🐦 Twitter / X        │  spreads │
│   └──────────────────┘            │  🎵 TikTok             │  fast    │
│           │                       └───────────────────────┘         │
│           ▼                                   │                      │
│  Photorealistic synthetic          Human eyes can no longer          │
│  images at near-zero cost          reliably spot fakes               │
│           │                                   │                      │
│           └─────────────────┬─────────────────┘                      │
│                             ▼                                        │
│                   🤖  AUTOMATED DETECTION NEEDED                     │
└──────────────────────────────────────────────────────────────────────┘
```

### 💥 Real-World Impact

| 🌍 Scenario | 📌 Harm |
|:---|:---|
| 🌋 Fake disaster images | Spread panic during real emergencies |
| 🗳️ Fabricated political imagery | Manipulate elections and public opinion |
| 📰 Synthetic news photographs | Destroy media credibility and public trust |
| 🎭 False context | Real images paired with completely misleading captions |
| 👤 Deepfake portraits | Damage reputations, enable fraud and harassment |

---

## ❓ Research Questions & Objectives

### 🔎 Research Questions

| 🏷️ ID | ❓ Question |
|:---:|:---|
| **RQ1** | How accurately can pretrained CNN architectures distinguish authentic from AI-generated images on the CIFAKE benchmark? |
| **RQ2** | Which architecture provides the best balance between detection accuracy and model efficiency? |
| **RQ3** | How do common social media transformations (compression, blur, resize, noise) affect detection performance? |
| **RQ4** | Can Grad-CAM visualizations provide interpretable, transparent evidence of model decision-making? |

### 🎯 Research Objectives

```
🎯  General Objective
    └── Develop and evaluate a deep learning framework for AI-generated
        image detection with emphasis on social media robustness

📌  Specific Objectives
    │
    ├── O1  ── Evaluate ResNet-50, EfficientNet-B0, MobileNetV3 on CIFAKE
    │          using transfer learning from ImageNet pretrained weights
    │
    ├── O2  ── Compare all models on Accuracy, Precision, Recall,
    │          F1-Score, and AUC-ROC on a held-out 20,000-image test set
    │
    ├── O3  ── Assess detection robustness under 10 social media
    │          image degradation conditions
    │
    └── O4  ── Apply Grad-CAM to provide visual, human-interpretable
               explanations of model predictions
```

---

## 📊 Dataset — CIFAKE

```
┌──────────────────────────────────────────────────────────────────┐
│                       📦  CIFAKE DATASET                         │
│            Bird & Lotfi (2024) — IEEE Access                     │
│  🔗 kaggle.com/datasets/birdy654/                                │
│     cifake-real-and-ai-generated-synthetic-images                │
├──────────────────────────────────────────────────────────────────┤
│                                                                  │
│  📷  REAL Images  (60,000)       🤖  FAKE Images  (60,000)       │
│  ┌────────────────────┐          ┌────────────────────┐          │
│  │  Source: CIFAR-10  │          │  Source: Stable    │          │
│  │  Authentic photos  │          │  Diffusion v1.4    │          │
│  │  32 × 32 pixels    │          │  AI-generated      │          │
│  │  10 object classes │          │  Synthetic images  │          │
│  └────────────────────┘          └────────────────────┘          │
│                                                                  │
│               🧮  Total: 120,000 images                          │
│               📜  License: CC0 (Public Domain)                   │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

### ✂️ Dataset Split

| 📂 Partition | 🔢 Size | 📊 Split | 🎯 Purpose |
|:---|:---:|:---:|:---|
| 🏋️ **Training** | 85,000 | 85% | Model learning |
| 🔧 **Validation** | 15,000 | 15% | Hyperparameter tuning |
| 🧪 **Test** | 20,000 | held-out | Final evaluation only |
| 📦 **Total** | **120,000** | — | — |

### 🔄 Preprocessing Pipeline

```
    📸  Raw Image  (32 × 32)
              │
              ▼
    ┌─────────────────────┐
    │  🔍 Resize to       │  →  224 × 224 pixels  (CNN standard input)
    │     224 × 224       │
    └──────────┬──────────┘
               │
         ┌─────┴──────┐
         │            │
    🏋️ Training    🧪 Test / Val
         │            │
         ▼            ▼
    🔀 Random     📐 Normalize
       HFlip         Only
       Rotate 10°    (no augmentation)
       ColorJitter
       Normalize
         │            │
         └─────┬──────┘
               ▼
    📏  ImageNet Normalization
        mean = [0.485, 0.456, 0.406]
        std  = [0.229, 0.224, 0.225]
```

---

## 🏗️ System Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                   🏗️  COMPLETE FRAMEWORK ARCHITECTURE               │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  📸 Input          🔄 Preprocessing    🧠 Feature         🎯 Output  │
│  Image (224×224) ──▶  Normalize     ──▶  Extractor    ──▶  Classify  │
│                       Augment           (Pretrained         2 cls   │
│                                          ImageNet)                   │
│                                              │                       │
│                              ┌───────────────┼───────────────┐       │
│                              │               │               │       │
│                        📱 Mobile       ⚡ Effic.       🏛️ Res-       │
│                         NetV3           NetB0          Net50         │
│                         ~2.5M           ~5.3M          ~25.6M params │
│                              │               │               │       │
│                              └───────────────┼───────────────┘       │
│                                              │                       │
│                                   ┌──────────▼──────────┐            │
│                                   │  🎲 Softmax Output  │            │
│                                   └──────────┬──────────┘            │
│                                              │                       │
│                           ┌──────────────────┼──────────────────┐    │
│                           │                                      │    │
│                  ✅ REAL  (class 1)                  ❌ FAKE  (class 0) │
│                  Confidence %                        Confidence %     │
│                           │                                      │    │
│                           └──────────────────┬───────────────────┘    │
│                                              │                       │
│                                   ┌──────────▼──────────┐            │
│                                   │  🔥 Grad-CAM        │            │
│                                   │  Visual Explanation │            │
│                                   └─────────────────────┘            │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 🤖 Deep Learning Models

### 🔭 Model Comparison

| 🤖 Model | 🔢 Parameters | 🏛️ Architecture | 💪 Strength | 🎯 Best For |
|:---|:---:|:---|:---|:---|
| 📱 **MobileNetV3-Small** | ~2.5M | Depthwise separable convolutions | Lightweight, fast inference | Mobile / edge deployment |
| ⚡ **EfficientNet-B0** | ~5.3M | Compound scaling (depth + width + resolution) | Best accuracy-to-size ratio | General deployment |
| 🏛️ **ResNet-50** | ~25.6M | Deep residual learning with skip connections | Strong, proven baseline | High-accuracy scenarios |

### 🔄 Transfer Learning Strategy

```
    🌍  ImageNet Weights
        (1.2M images, 1000 classes)
                │
                │  📦 Transfer Learning
                ▼
    🧊  Pretrained Feature Extractor
        (frozen backbone — fast convergence)
                │
                ▼
    🔥  Fine-tune on CIFAKE
        (120K images, 2 classes: REAL / FAKE)
                │
        ┌───────┼───────┐
        │       │       │
   📱 Mobile  ⚡ Effic. 🏛️ ResNet
    V3-Small    B0       -50
    Linear     Linear   Linear
   (1024→2)  (1280→2) (2048→2)
```

---

## ⚙️ Training Configuration

| ⚙️ Parameter | 🔢 Value | 💡 Reason |
|:---|:---:|:---|
| 🔁 **Epochs** | 5 | Sufficient for convergence with pretrained weights |
| 📦 **Batch Size** | 64 | Optimal for T4 GPU 16 GB VRAM |
| 🧮 **Optimizer** | Adam | Adaptive LR, fast and stable convergence |
| 📉 **Learning Rate** | 0.001 | Standard for transfer learning fine-tuning |
| 📊 **Scheduler** | StepLR (step=3, γ=0.1) | Reduces LR to prevent oscillation near optimum |
| 📐 **Loss Function** | CrossEntropyLoss | Standard for binary / multi-class classification |
| ⚡ **GPU (Training)** | NVIDIA Tesla T4 (16 GB) | Google Colab |
| 🔥 **Framework** | PyTorch 2.6.0+cu124 | Deep learning framework |
| 🌱 **Random Seed** | 42 | Full reproducibility |

---

## 📈 Experimental Results

### 🏆 Model Performance on Clean Images

> **📊 TABLE I — Held-Out Test Set Performance (20,000 images)**

| 🤖 Model | 🎯 Accuracy | 🔬 Precision | 📡 Recall | 🏅 F1-Score | 📈 AUC-ROC |
|:---|:---:|:---:|:---:|:---:|:---:|
| 📱 MobileNetV3-Small | 98.51% | 99.02% | 97.99% | 98.50% | 99.89% |
| ⚡ **EfficientNet-B0** | **98.61%** ✅ | **99.03%** ✅ | **98.18%** ✅ | **98.60%** ✅ | 99.88% |
| 🏛️ ResNet-50 | 96.99% | 97.02% | 96.96% | 96.99% | 99.57% |

> 🥇 **Winner: EfficientNet-B0** — Best accuracy (98.61%) and F1-score (98.60%) with only 5.3M parameters.

### 📊 Visual Comparison

```
📊  Accuracy Comparison  (%)
════════════════════════════════════════════════════════════════

📱 MobileNetV3  │████████████████████████████████████▉│  98.51%
⚡ EfficientNet │█████████████████████████████████████│  98.61%  🥇 BEST
🏛️ ResNet-50    │██████████████████████████████████▊  │  96.99%
                └──────────────────────────────────────────────
                 94%          96%           98%        100%

📊  F1-Score Comparison  (%)
════════════════════════════════════════════════════════════════

📱 MobileNetV3  │████████████████████████████████████▉│  98.50%
⚡ EfficientNet │█████████████████████████████████████│  98.60%  🥇 BEST
🏛️ ResNet-50    │██████████████████████████████████▊  │  96.99%
                └──────────────────────────────────────────────
                 94%          96%           98%        100%

📊  AUC-ROC Comparison  (%)
════════════════════════════════════════════════════════════════

📱 MobileNetV3  │██████████████████████████████████████│  99.89%  🥇 BEST
⚡ EfficientNet │██████████████████████████████████████│  99.88%
🏛️ ResNet-50    │█████████████████████████████████████▌│  99.57%
                └──────────────────────────────────────────────
                 98.0%        98.5%         99.0%      100%
```

### 💡 Key Observations

| 🔎 Finding | 📌 Detail |
|:---|:---|
| ✅ All models > 96% accuracy | Transfer learning is highly effective for this binary task |
| 🥇 EfficientNet-B0 wins overall | Compound scaling optimally balances depth, width, and resolution |
| 📱 MobileNetV3 near-identical at 2.5M params | Best lightweight option for edge / mobile deployment |
| 🏛️ ResNet-50 slightly lower | 25.6M parameters need more epochs to fully converge |
| 📈 All AUC-ROC > 99.5% | Excellent discrimination across all classification thresholds |

---

## 🌐 Social Media Degradation Analysis

> 🧪 **Novel Contribution** — We test how well each detector holds up *after* an image has been processed by a social media platform.

### 🔨 Degradation Conditions

```
📱  Social Media Image Transformations Tested
══════════════════════════════════════════════════════════════════

🗜️  JPEG Compression      Simulates: WhatsApp, Facebook, Telegram
    ├── Quality = 75      (light compression)
    ├── Quality = 50      (medium — Facebook default)
    └── Quality = 25      (heavy compression)

📏  Resizing              Simulates: Thumbnail generation
    ├── 112px → 224px     (moderate downsampling)
    └──  64px → 224px     (aggressive downsampling)

🌫️  Gaussian Blur         Simulates: Encoding artifacts
    ├── Kernel 3×3        (mild blur)
    └── Kernel 5×5        (strong blur)

📡  Additive Noise        Simulates: Transmission / sensor noise
    ├── σ = 10            (light noise)
    └── σ = 25            (heavy noise)
```

### 📉 Degradation Results

> **📊 TABLE II — EfficientNet-B0 Accuracy Under Social Media Degradation**

| 🔨 Condition | 🎯 Accuracy | 📉 Drop | 🚦 Status |
|:---|:---:|:---:|:---:|
| ✅ **Original (Baseline)** | **98.61%** | — | 🟢 Baseline |
| 🗜️ JPEG Quality = 75 | 98.59% | −0.02% | 🟢 Robust |
| 🗜️ JPEG Quality = 50 | 98.80% | +0.19% | 🟢 Robust |
| 🗜️ JPEG Quality = 25 | 98.75% | +0.14% | 🟢 Robust |
| 🌫️ Gaussian Blur 3×3 | 98.33% | −0.28% | 🟢 Robust |
| 📏 Resize to 112px | 96.88% | −1.73% | 🟡 Minor Drop |
| 🌫️ Gaussian Blur 5×5 | 96.77% | −1.84% | 🟡 Minor Drop |
| 📡 Additive Noise σ=25 | 79.58% | −19.03% | 🔴 Significant |
| 📏 Resize to 64px | 75.05% | −23.56% | 🔴 Significant |
| 📡 **Additive Noise σ=10** | **63.39%** | **−35.22%** | 🔴 **Severe** |

### 🚦 Robustness Summary

```
🚦  Robustness Spectrum
══════════════════════════════════════════════════════════════════════

🟢  ROBUST  (drop ≤ 2%)
    ├── JPEG compression  Q=75, Q=50, Q=25
    └── Gaussian Blur  3×3
    ✅  Safe for Facebook · WhatsApp · Telegram pipelines

🟡  MINOR DROP  (drop ≤ 5%)
    ├── Resize to 112px  (−1.73%)
    └── Gaussian Blur 5×5  (−1.84%)
    ⚠️  Acceptable for most real-world conditions

🔴  SIGNIFICANT / SEVERE  (drop > 5%)
    ├── Additive Noise  σ=25   (−19.03%)
    ├── Resize to 64px         (−23.56%)
    └── Additive Noise  σ=10   (−35.22%)  ← MOST DAMAGING
    ❌  Requires noise-augmented / robustness-aware training
```

> 🔑 **Critical Finding:** JPEG compression does **not** damage detection — the model stays reliable after WhatsApp/Facebook upload. But **additive noise** and **aggressive downsampling** are severe threats. Even light Gaussian noise (σ=10) causes a 35% accuracy collapse, because it destroys the fine-grained texture signals the model relies on most.

---

## 🔥 Grad-CAM Explainability

> Grad-CAM (**Gradient-weighted Class Activation Mapping**) highlights which pixels influenced the model's prediction — answering *why*, not just *what*.

### ⚙️ How Grad-CAM Works

```
    📸  Input Image
              │
              ▼
    🔄  Forward Pass through CNN
              │
              ▼
    📐  Compute gradient of class score
        w.r.t. the final convolutional layer
              │
              ▼
    ⚖️  Weight feature maps by gradients
              │
              ▼
    🗺️  Generate activation heatmap
              │
              ▼
    🎨  Overlay on original image
              │
              ▼
    🔴  Red   = most influential region
    🔵  Blue  = least influential region
```

### 🔎 What the Model Focuses On

| 🖼️ Image Type | 🔥 Grad-CAM Activation Pattern |
|:---|:---|
| ❌ **FAKE (AI-generated)** | Textural inconsistencies · boundary artifacts · unnaturally uniform backgrounds from diffusion outputs |
| ✅ **REAL (authentic photo)** | Natural high-frequency texture regions · organic edges · complex natural detail patches |

> 💡 This explains the noise vulnerability — additive noise destroys the fine-grained texture features the model relies on most, causing accuracy to collapse by up to 35%.

---

## 🖼️ Visualizations

> All figures are generated from the training notebook and are included in this repository.

---

### 📊 Figure 1 — CIFAKE Dataset Samples

![CIFAKE Sample Images](01_sample_images.png)

**What it shows:** Representative REAL (CIFAR-10 photographs) and FAKE (Stable Diffusion v1.4 generated) samples from the CIFAKE dataset at 32×32 pixel resolution, resized to 224×224 for input.
**Key takeaway:** Even visually, the classes can be difficult to distinguish at this resolution — motivating the need for deep learning detection.

---

### 📉 Figure 2 — MobileNetV3 Training Curves

![MobileNetV3 Training Curves](03_mobilenet_curves.png)

**What it shows:** Training and validation accuracy / loss curves for MobileNetV3-Small across 5 epochs.
**Key takeaway:** Rapid convergence within 2 epochs — pretrained ImageNet weights provide an excellent starting point even for a lightweight 2.5M-parameter model.

---

### 📉 Figure 3 — EfficientNet-B0 Training Curves

![EfficientNet-B0 Training Curves](04_efficientnet_curves.png)

**What it shows:** Training and validation accuracy / loss curves for EfficientNet-B0 across 5 epochs.
**Key takeaway:** Smooth convergence to 98.61% — compound scaling yields the best final accuracy of all three models.

---

### 📉 Figure 4 — ResNet-50 Training Curves

![ResNet-50 Training Curves](05_resnet_curves.png)

**What it shows:** Training and validation accuracy / loss curves for ResNet-50 across 5 epochs.
**Key takeaway:** Slower convergence than the lighter models — 25.6M parameters require more epochs to fully tune on a 2-class problem.

---

### 🟦 Figure 5 — MobileNetV3 Confusion Matrix

![MobileNetV3 Confusion Matrix](06_mobilenet_cm.png)

**What it shows:** 2×2 confusion matrix for MobileNetV3 on the 20,000-image test set.
**Key takeaway:** Strong diagonal dominance at 98.51% — very few misclassifications of REAL as FAKE or vice versa.

---

### 🟩 Figure 6 — EfficientNet-B0 Confusion Matrix

![EfficientNet-B0 Confusion Matrix](07_efficientnet_cm.png)

**What it shows:** 2×2 confusion matrix for EfficientNet-B0 — the best-performing model.
**Key takeaway:** Fewest off-diagonal errors of all three models, confirming 98.61% accuracy. 99.03% precision means almost no real images are falsely flagged as AI-generated.

---

### 🟥 Figure 7 — ResNet-50 Confusion Matrix

![ResNet-50 Confusion Matrix](08_resnet_cm.png)

**What it shows:** 2×2 confusion matrix for ResNet-50.
**Key takeaway:** Still strong at 96.99%, but slightly more errors than the lighter models — suggesting the deeper architecture needs more training epochs on this task.

---

### 📊 Figure 8 — Model Performance Comparison

![Model Comparison Chart](09_model_comparison1.png)

**What it shows:** Side-by-side bar chart comparing Accuracy, Precision, Recall, F1-Score, and AUC-ROC across all three models.
**Key takeaway:** EfficientNet-B0 (blue) leads on all primary metrics. MobileNetV3 (orange) is nearly identical at 1/5th the parameter count — the best lightweight choice.

---

### 🔥 Figure 9 — Grad-CAM Heatmap Visualization

![Grad-CAM Visualization](10_gradcam_visualization1.png)

**What it shows:** Grad-CAM heatmaps overlaid on REAL and FAKE test images for EfficientNet-B0. Red = most influential region, Blue = least influential.
**Key takeaway:** For FAKE images, the model activates strongly on textural boundary artifacts and unnaturally smooth regions — the hallmarks of diffusion-model outputs. For REAL images, it activates on organic high-frequency texture details.

---

### 🌐 Figure 10 — Social Media Degradation Chart

![Degradation Chart](11_degradation_chart1.png)

**What it shows:** EfficientNet-B0 accuracy across all 10 social media degradation conditions, compared against the 98.61% baseline.
**Key takeaway:** JPEG compression causes zero meaningful drop (model is deployment-ready for Facebook/WhatsApp). Aggressive noise and resizing are the only serious threats, dropping accuracy to as low as 63.39%.

---

## 🏆 Key Findings & Conclusions

```
╔═══════════════════════════════════════════════════════════════════╗
║                  🏆  KEY FINDINGS AT A GLANCE                    ║
╠═══════════════════════════════════════════════════════════════════╣
║                                                                   ║
║  🥇  EfficientNet-B0  ——  BEST OVERALL MODEL                     ║
║      ├── 🎯 Accuracy   :  98.61%  (highest)                      ║
║      ├── 🏅 F1-Score   :  98.60%  (highest)                      ║
║      ├── 🔬 Precision  :  99.03%  (highest)                      ║
║      ├── 📡 Recall     :  98.18%                                 ║
║      └── 📈 AUC-ROC    :  99.88%                                 ║
║                                                                   ║
║  🥈  MobileNetV3  ——  BEST LIGHTWEIGHT MODEL                     ║
║      ├── 🎯 Accuracy   :  98.51%  (comparable to EfficientNet)   ║
║      ├── 🔢 Parameters :  ~2.5M   (5× fewer than EfficientNet)   ║
║      └── 📱 Best for   :  Mobile & edge deployment               ║
║                                                                   ║
║  🌐  SOCIAL MEDIA ROBUSTNESS                                     ║
║      ├── 🗜️  JPEG Compression  :  ✅ ROBUST   (no sig. drop)     ║
║      ├── 🌫️  Gaussian Blur     :  ✅ ROBUST   (< 2% drop)        ║
║      ├── 📏  Resize 112px       :  ⚠️  MINOR   (−1.73%)          ║
║      ├── 📏  Resize 64px        :  ❌ SEVERE   (−23.56%)          ║
║      └── 📡  Noise σ=10         :  ❌ SEVERE   (−35.22%)          ║
║                                                                   ║
║  🔥  GRAD-CAM FINDING                                            ║
║      Model focuses on texture inconsistencies and boundary       ║
║      artifacts in AI-generated images. Noise destroys these      ║
║      features — explaining the accuracy collapse.                ║
║                                                                   ║
╚═══════════════════════════════════════════════════════════════════╝
```

### 🧩 Practical Implications

| 👥 Stakeholder | 💡 Implication |
|:---|:---|
| 🏢 **Platform operators** | Framework survives JPEG compression — deployable on Facebook / WhatsApp content moderation pipelines |
| 🔍 **Fact-checkers** | Grad-CAM provides transparent visual evidence to support (not replace) human verification |
| 🔬 **Researchers** | Noise and aggressive resizing robustness gaps need noise-augmented training strategies |
| 🏛️ **Policymakers** | AI detection must complement media literacy education — not replace critical thinking |

### 🚫 Limitations & 🔭 Future Work

| ❌ Current Limitation | ➡️ Future Direction |
|:---|:---|
| CIFAKE uses only 32×32px images | Evaluate on GenImage (high-resolution dataset) |
| Single generator: Stable Diffusion only | Test cross-generator generalization (DALL·E, Midjourney) |
| Only 5 training epochs | Extended training with cosine LR scheduling |
| No real social-media-collected data | Collect actual Facebook / WhatsApp shared images |
| Grad-CAM is post-hoc explanation only | Explore inherently interpretable architectures |
| No multi-modal verification | Combine image detection with text claim verification |
| Binary classification only | Extend to multi-class (which generator produced the image?) |
| No real-time inference benchmark | Deploy and benchmark on edge devices (phones, Raspberry Pi) |

---

## 🛠️ Technology Stack

### 📚 Core Libraries

<div align="center">

| 📂 Category | 📦 Library | 🔢 Version | 🎯 Purpose |
|:---|:---:|:---:|:---|
| 🔥 **Deep Learning** | PyTorch | 2.6.0+cu124 | Model training and inference |
| 👁️ **Computer Vision** | Torchvision | 0.21.0+cu124 | Pretrained models, transforms |
| 🖼️ **Image Processing** | OpenCV | 5.1.0 | Degradation experiment operations |
| 📷 **Image Handling** | Pillow | 13.0.0 | Image loading and format conversion |
| 🔥 **Explainability** | pytorch-grad-cam | Latest | Grad-CAM heatmap visualization |
| 📊 **Metrics** | Scikit-learn | 1.9.1 | Accuracy, F1-Score, AUC-ROC |
| 🔢 **Numerical** | NumPy | 2.4.6 | Array and matrix operations |
| 📈 **Visualization** | Matplotlib | 3.11.2 | Graphs, training curves, charts |

</div>

### 💻 Hardware

| 🔧 Component | 📌 Specification |
|:---|:---|
| 🖥️ **CPU** | Intel Core i5 |
| 🧠 **RAM** | 16 GB |
| ⚡ **GPU (Local)** | NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM) |
| ☁️ **GPU (Training)** | NVIDIA Tesla T4 (16 GB VRAM) — Google Colab |
| 🔌 **CUDA Version** | 12.4 |
| 🐍 **Python** | 3.11.9 |
| 🪟 **OS** | Windows 11 |

---

## 📁 Project Structure

```
📂  d:\inssc2026\
│
├── 📄  README.md                           ← You are here ⭐
├── 📓  INSSC_2026_Training.ipynb           ← Complete training notebook
│
├── 🖼️  01_sample_images.png               ← Fig. 1  — CIFAKE dataset samples
├── 🖼️  03_mobilenet_curves.png            ← Fig. 2  — MobileNetV3 training curves
├── 🖼️  04_efficientnet_curves.png         ← Fig. 3  — EfficientNet-B0 curves
├── 🖼️  04_efficientnet_curves1.png        ← Fig. 3b — EfficientNet-B0 curves (alt)
├── 🖼️  05_resnet_curves.png               ← Fig. 4  — ResNet-50 training curves
├── 🖼️  06_mobilenet_cm.png                ← Fig. 5  — MobileNetV3 confusion matrix
├── 🖼️  07_efficientnet_cm.png             ← Fig. 6  — EfficientNet-B0 conf. matrix
├── 🖼️  08_resnet_cm.png                   ← Fig. 7  — ResNet-50 confusion matrix
├── 🖼️  09_model_comparison1.png           ← Fig. 8  — Model comparison bar chart
├── 🖼️  10_gradcam_visualization1.png      ← Fig. 9  — Grad-CAM heatmaps
├── 🖼️  11_degradation_chart1.png          ← Fig. 10 — Degradation results chart
│
├── 📑  INSSC2026_Presentation_.pdf         ← Conference presentation (PDF)
├── 📊  INSSC2026_Presentation_.pptx        ← Conference presentation (PPTX)
└── 📄  INSSC_2026_Paper_REVISED.pdf        ← ✅ Final revised paper (PDF)
```

### 📌 Key Files

| 📄 File | 🎯 Purpose |
|:---|:---|
| `INSSC_2026_Paper_REVISED.pdf` | ✅ Final submission-ready paper |
| `INSSC_2026_Training.ipynb` | Complete training + evaluation notebook |
| `INSSC2026_Presentation_.pptx` | Conference presentation slides |
| `10_gradcam_visualization1.png` | Grad-CAM heatmap (Figure 9) |
| `11_degradation_chart1.png` | Social media robustness chart (Figure 10) |
| `09_model_comparison1.png` | Model accuracy comparison chart (Figure 8) |

---

## 🚀 How to Reproduce

### 📋 Prerequisites

```bash
# System requirements
Python  >= 3.10
RAM     >= 16 GB
GPU     >= 4 GB VRAM  (or use Google Colab T4)
OS      :  Windows / Linux / macOS
```

### Step 1 — 🛠️ Environment Setup

```bash
# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS

# Install PyTorch with CUDA 12.4
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# Install remaining dependencies
pip install opencv-python pillow matplotlib numpy pandas scikit-learn grad-cam jupyter
```

### Step 2 — ✅ Verify GPU

```python
import torch
print(torch.cuda.is_available())       # Expected: True
print(torch.cuda.get_device_name(0))   # Expected: NVIDIA GeForce RTX 3050
print(torch.__version__)               # Expected: 2.6.0+cu124
```

### Step 3 — 📦 Download CIFAKE Dataset

```bash
# Option A — Kaggle CLI
kaggle datasets download -d birdy654/cifake-real-and-ai-generated-synthetic-images
unzip cifake*.zip -d ./cifake

# Option B — Browser download
# https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images
```

```
cifake/
├── train/
│   ├── REAL/   (50,000 images)
│   └── FAKE/   (50,000 images)
└── test/
    ├── REAL/   (10,000 images)
    └── FAKE/   (10,000 images)
```

### Step 4 — 🏋️ Run the Training Notebook

Open `INSSC_2026_Training.ipynb` and run all cells in order:

| 🔢 Cell | ⚙️ Action | ⏱️ Time |
|:---:|:---|:---:|
| Cell 1 | Environment verification | < 1 min |
| Cell 2 | Dataset verification | < 1 min |
| Cell 3 | Load & prepare data loaders | 2–3 min |
| Cell 4 | Define model architectures + functions | < 1 min |
| Cell 5 | Pre-training checklist | < 1 min |
| Cell 6 | 🏋️ Train MobileNetV3 | ~15–20 min |
| Cell 7 | 🏋️ Train EfficientNet-B0 | ~20–25 min |
| Cell 8 | 🏋️ Train ResNet-50 | ~25–30 min |
| Cell 9 | 📊 Comparison table + bar chart | 2–3 min |
| Cell 10 | 🔥 Grad-CAM visualization | 3–5 min |
| Cell 11 | 🌐 Degradation experiments (10 conditions) | 10–15 min |
| Cell 12 | 📋 Final summary + download artifacts | 1–2 min |

> ⏱️ **Total estimated time: ~90–110 minutes on T4 GPU**

### Step 5 — ✅ Expected Outputs

```
✅  MobileNetV3_best.pth             trained model weights
✅  EfficientNet_best.pth             trained model weights
✅  ResNet50_best.pth                 trained model weights
✅  01_sample_images.png              Figure 1  — dataset samples
✅  03_mobilenet_curves.png           Figure 2  — MobileNetV3 curves
✅  04_efficientnet_curves.png        Figure 3  — EfficientNet curves
✅  07_efficientnet_cm.png            Figure 6  — best model conf. matrix
✅  09_model_comparison1.png          Figure 8  — model comparison chart
✅  10_gradcam_visualization1.png     Figure 9  — Grad-CAM heatmaps
✅  11_degradation_chart1.png         Figure 10 — degradation chart
```

### 🛠️ Troubleshooting

| ⚠️ Issue | ✅ Fix |
|:---|:---|
| Import errors | `pip install --upgrade torch torchvision` |
| CUDA not available | Select GPU runtime in Google Colab (Runtime → Change runtime type → T4 GPU) |
| Out of memory | Reduce batch size from 64 to 32 |
| Accuracy doesn't match | Verify `random_state=42` / `torch.manual_seed(42)` in all cells |

---

## 📝 Paper & Citation

### 📄 Paper Information

| 📌 Field | 📋 Detail |
|:---|:---|
| 📰 **Title** | AI-Generated Image Detection: A Deep Learning Framework for Visual Misinformation Analysis on Social Media |
| 👥 **Authors** | Shyam Kishor Sah, Pandit Dhananjay, Nitika K. Yadav, Amit K. Shrivastava |
| 🏛️ **Conference** | INSSC 2026 — Indo–Nepal Social Science Conference |
| 📍 **Venue** | ACEM, Kathmandu, Nepal |
| 📅 **Date** | December 18–20, 2026 |
| 📐 **Format** | IEEE Citation · Single Column · A4 · TNR 12pt · 1.5 spacing |
| 📏 **Length** | ~4,800 words · 5 tables · 6 figures · 25 references |
| 🔑 **Keywords** | AI-generated image detection · deep learning · visual misinformation · CNN · transfer learning · Grad-CAM |

### 🗂️ Paper Structure

```
📄  PAPER STRUCTURE  (INSSC_2026_Paper_REVISED.pdf)
════════════════════════════════════════════════════════════════════
            📝  Abstract  (250 words)
            🔑  Keywords  (6)
                    │
            ├── 1   Introduction
            │       ├── A.  Background and Motivation
            │       ├── B.  Problem Statement
            │       ├── C.  Research Gap
            │       ├── D.  Research Questions  (RQ1–RQ4)
            │       ├── E.  Research Objectives  (O1–O4)
            │       ├── F.  Contributions  (4 points)
            │       └── G.  Organisation of the Paper
            │
            ├── 2   Literature Review
            │       ├── A.  AI-Generated Images & Misinformation
            │       ├── B.  Deep Learning for Image Classification
            │       ├── C.  AI-Generated Image Detection Methods
            │       ├── D.  Explainability with Grad-CAM
            │       ├── E.  Robustness Under Degradation
            │       └── F.  Research Gap  (TABLE I)
            │
            ├── 3   Research Methodology
            │       ├── A.  Research Design
            │       ├── B.  Dataset  (TABLE II)
            │       ├── C.  Preprocessing & Augmentation
            │       ├── D.  Model Architectures  (TABLE III)
            │       ├── E.  Training Configuration
            │       ├── F.  Evaluation Metrics  (Eq. 1–2)
            │       ├── G.  Social Media Degradation Protocol
            │       └── H.  Explainability Method
            │
            ├── 4   Results & Findings
            │       ├── A.  Sample Dataset Visualisation  (Fig. 1)
            │       ├── B.  Overall Model Performance  (TABLE IV)
            │       ├── C.  Model Performance Comparison  (Fig. 2)
            │       ├── D.  Training Convergence  (Fig. 3)
            │       ├── E.  Confusion Matrix Analysis  (Fig. 4)
            │       ├── F.  Social Media Degradation  (TABLE V + Fig. 5)
            │       └── G.  Explainability Analysis  (Fig. 6)
            │
            ├── 5   Discussion
            │       ├── A.  Interpretation of Model Performance
            │       ├── B.  Comparison with Prior Studies
            │       ├── C.  Robustness Findings & Implications
            │       └── D.  Grad-CAM Interpretability
            │
            ├── 6   Conclusion
            │
            ├── 7   Implications & Recommendations
            │
            ├── 8   Limitations & Future Research
            │       ├── A.  Limitations  (7 points)
            │       └── B.  Future Research Directions  (8 directions)
            │
            ├── 📚  References  [1]–[25]  (IEEE format, 8pt TNR)
            └── 🙏  Acknowledgment
```

### 🔑 Key References

| # | 📚 Reference | 🎯 Relevance |
|:---:|:---|:---|
| [1] | Rombach et al. (2022) — Stable Diffusion | Foundation of AI image generation used in CIFAKE |
| [2] | Vosoughi et al. (2018) — Spread of fake news | Misinformation motivation and scale |
| [8] | Selvaraju et al. (2017) — Grad-CAM | Explainability method used in this paper |
| [9] | Bird & Lotfi (2024) — CIFAKE | **Primary dataset for all experiments** |
| [13] | He et al. (2016) — ResNet | ResNet-50 architecture used |
| [14] | Tan & Le (2019) — EfficientNet | EfficientNet-B0 architecture used |
| [15] | Howard et al. (2019) — MobileNetV3 | MobileNetV3-Small architecture used |
| [21] | Sah et al. (2026) — ICOIICS paper | Authors' prior published work |

### 📎 BibTeX Citation

```bibtex
@inproceedings{sah2026aiimage,
  title     = {AI-Generated Image Detection: A Deep Learning Framework
               for Visual Misinformation Analysis on Social Media},
  author    = {Sah, Shyam Kishor and Dhananjay, Pandit and
               Yadav, Nitika K. and Shrivastava, Amit K.},
  booktitle = {Proceedings of the Indo--Nepal Social Science
               Conference (INSSC 2026)},
  year      = {2026},
  address   = {Kathmandu, Nepal},
  month     = dec,
  pages     = {1--8}
}
```

---

## 🗺️ Research Journey

```
                    📅  RESEARCH  TIMELINE
    ════════════════════════════════════════════════════════════

    🧭  Step 1  │  Topic Selection
                │  └── Deep learning for AI image detection
                │       targeting INSSC 2026 Themes 5 & 7
                │
    📦  Step 2  │  Dataset
                │  └── CIFAKE downloaded from Kaggle
                │       120,000 images · 32×32px · CC0 license
                │
    🛠️  Step 3  │  Environment Setup
                │  └── Python 3.11.9 + PyTorch 2.6.0+cu124
                │       RTX 3050 (local) + T4 GPU (Colab)
                │
    🏋️  Step 4  │  Training Pipeline
                │  └── 3 models × 5 epochs
                │       ~90–110 min total training time
                │
    📊  Step 5  │  Evaluation
                │  └── 5 metrics on 20,000 test images
                │       EfficientNet-B0 wins (98.61%)
                │
    🌐  Step 6  │  Degradation Experiments
                │  └── 10 social media conditions tested
                │       JPEG = robust · noise & resize = threat
                │
    🔥  Step 7  │  Explainability  (Grad-CAM)
                │  └── Applied to best model (EfficientNet-B0)
                │       Texture features confirmed as key signal
                │
    ✍️  Step 8  │  Paper Writing
                │  └── IEEE format · 8 sections · 4,800 words
                │       5 tables · 6 figures · 25 IEEE references
                │
    ✅  Step 9  │  Final Paper
                └── INSSC_2026_Paper_REVISED.pdf  🎉
```

---

## 📌 Quick Reference

<div align="center">

| 📌 Item | 📋 Value |
|:---:|:---|
| 🥇 **Best model** | EfficientNet-B0 |
| 🎯 **Best accuracy** | 98.61% |
| 📦 **Dataset** | CIFAKE (120,000 images, CC0) |
| ⏱️ **Training time** | ~90–110 min on T4 GPU |
| 🌐 **Robustness** | ✅ Strong vs JPEG · ❌ Weak vs noise |
| 📄 **Final paper** | `INSSC_2026_Paper_REVISED.pdf` |
| 📊 **Presentation** | `INSSC2026_Presentation_.pptx` |
| 🏛️ **Conference** | INSSC 2026, ACEM Kathmandu |
| 📅 **Conference dates** | December 18 – 20, 2026 |
| 📐 **Paper format** | IEEE · A4 · TNR 12pt · 1.5 spacing |
| 📚 **Citations** | 25 IEEE-format references |
| 🌱 **Seed** | 42 (fully reproducible) |
| 🎓 **Institution** | NCIT, Lalitpur, Nepal |

</div>

---

## 🙏 Acknowledgments

We thank:
- **Nepal College of Information Technology (NCIT)** — for computational resources and research support
- **Department of Computer Engineering, NCIT** — for faculty guidance and infrastructure
- **Kaggle & Bird / Lotfi (2024)** — for the open-source CIFAKE dataset
- **The PyTorch and pytorch-grad-cam communities** — for maintaining world-class open-source libraries
- **ACEM & INSSC 2026 organizers** — for the platform to present this research

---

<div align="center">

---

🎓 **Department of Computer Engineering**
🏫 **Nepal College of Information Technology (NCIT), Lalitpur, Nepal**

---

*Submitted to the Indo–Nepal Social Science Conference (INSSC 2026)*
*All experiments are reproducible with random seed 42.*

---

⭐ *If this research helped you, please consider citing the paper!* ⭐

</div>
