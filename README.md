<div align="center">

# 🧠 AI-Generated Image Detection
### A Deep Learning Framework for Visual Misinformation Analysis on Social Media

<br/>

[![Conference](https://img.shields.io/badge/🏛️%20Conference-INSSC%202026-1a73e8?style=for-the-badge)](https://inssc2026.org)
[![Status](https://img.shields.io/badge/✅%20Status-Completed-27ae60?style=for-the-badge)](#)
[![Python](https://img.shields.io/badge/🐍%20Python-3.11.9-f7c948?style=for-the-badge&logo=python&logoColor=black)](https://python.org)
[![PyTorch](https://img.shields.io/badge/🔥%20PyTorch-2.6.0+cu124-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![GPU](https://img.shields.io/badge/⚡%20GPU-NVIDIA%20RTX%203050-76b900?style=for-the-badge&logo=nvidia&logoColor=white)](#)
[![NCIT](https://img.shields.io/badge/🎓%20NCIT-Lalitpur%2C%20Nepal-8e44ad?style=for-the-badge)](#)

<br/>

> **🎯 Can a machine reliably tell a real photo from an AI-generated one — even after WhatsApp compression?**
> This paper answers that question with a 98.61% accuracy deep learning framework, complete with Grad-CAM visual explanations.

<br/>

---

</div>

## 📋 Table of Contents

| # | Section | Quick Summary |
|---|---|---|
| 1 | [🏛️ Conference Details](#-conference-details) | INSSC 2026, ACEM Kathmandu, Dec 18–20 |
| 2 | [👨‍💻 Authors](#-authors) | 4 authors from NCIT, Lalitpur |
| 3 | [🎯 Project Overview](#-project-overview) | What this research is about |
| 4 | [🔍 Research Problem](#-research-problem) | Why AI image detection matters |
| 5 | [❓ Research Questions & Objectives](#-research-questions--objectives) | RQ1–RQ4, O1–O4 |
| 6 | [📊 Dataset](#-dataset) | CIFAKE — 120,000 images |
| 7 | [🏗️ System Architecture](#️-system-architecture) | Full pipeline overview |
| 8 | [🤖 Deep Learning Models](#-deep-learning-models) | MobileNetV3, EfficientNet-B0, ResNet-50 |
| 9 | [⚙️ Training Configuration](#️-training-configuration) | Hyperparameters & hardware |
| 10 | [📈 Experimental Results](#-experimental-results) | 98.61% accuracy! |
| 11 | [🌐 Social Media Robustness](#-social-media-degradation-analysis) | 10 degradation conditions tested |
| 12 | [🔥 Grad-CAM Explainability](#-grad-cam-explainability) | Why the model decides what it decides |
| 13 | [🛠️ Technology Stack](#️-technology-stack) | Full library & hardware list |
| 14 | [📁 Project Structure](#-project-structure) | File & folder layout |
| 15 | [🚀 How to Reproduce](#-how-to-reproduce) | Step-by-step setup |
| 16 | [📝 Paper & Citation](#-paper--citation) | BibTeX, paper structure |
| 17 | [🏆 Key Findings](#-key-findings--conclusions) | TL;DR results summary |
| 18 | [🗺️ Research Journey](#️-research-journey) | Timeline from idea to paper |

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
║  🏫 Organiser      :  ACEM, Kathmandu (Tribhuvan University)         ║
║  🤝 Knowledge      :  Dept. of Business Administration,              ║
║     Partner          Assam University, Silchar, India               ║
║                                                                      ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║
║  📂 Paper Theme 5  :  Technology, Engineering, Economy & Social      ║
║                       Impact  (AI, Cyber Security, Smart Societies) ║
║  📂 Paper Theme 7  :  Literature, Culture, Identity                  ║
║                       (Deepfakes, Challenge of Truth)                ║
║                                                                      ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║
║  📐 Format  :  IEEE Citation · Times New Roman 12pt · 1.5 spacing    ║
║  📏 Length  :  Min 5 pages / 2,500 words  (Applied Sciences)         ║
║  📄 Actual  :  ~4,800 words · 8+ sections · 5 tables · 6 figures     ║
║                                                                      ║
╚══════════════════════════════════════════════════════════════════════╝
```

### 📅 Important Dates

| 📌 Event | 🗓️ Date |
|---|---|
| Abstract Submission Deadline | November 30, 2026 |
| Full Paper Submission Window | December 1 – 5, 2026 |
| Review & Revision Period | December 3 – 4, 2026 |
| Acceptance Notification | December 5, 2026 |
| Registration Deadline (Nepal) | December 7, 2026 |
| 🎉 **Conference Days** | **December 18 – 20, 2026** |

---

## 👨‍💻 Authors

<div align="center">

| 👤 Author | 📧 Email | 🏫 Institution |
|---|---|---|
| **Shyam Kishor Sah** ⭐ | shyam.231339@ncit.edu.np | Nepal College of Information Technology |
| **Pandit Dhananjay** | pandit.231328@ncit.edu.np | Nepal College of Information Technology |
| **Nitika K. Yadav** | nitika.231325@ncit.edu.np | Nepal College of Information Technology |
| **Amit K. Shrivastava** *(Supervisor)* | amit.shrivastava@ncit.edu.np | Nepal College of Information Technology |

</div>

```
🎓 Department   :  Computer Engineering
🏫 Institution  :  Nepal College of Information Technology (NCIT)
📍 Location     :  Lalitpur, Nepal
🌐 Affiliation  :  Pokhara University
```

---

## 🎯 Project Overview

> 🤖 Generative AI tools — Stable Diffusion, DALL·E, Midjourney — now produce images indistinguishable from real photographs.
> This research builds and evaluates a **deep learning detection framework** using transfer learning to flag AI-generated images
> before they can spread as visual misinformation on social media.

```
┌────────────────────────────────────────────────────────────────────┐
│                       🎯  RESEARCH GOAL                            │
├────────────────────────────────────────────────────────────────────┤
│                                                                    │
│   📸  Input Image                                                  │
│       (from Social Media)                                          │
│              │                                                     │
│              ▼                                                     │
│   ┌──────────────────────┐                                         │
│   │  🧠 Deep Learning    │  ──▶  ✅  REAL  (authentic photo)       │
│   │     Framework        │  ──▶  ❌  FAKE  (AI-generated image)    │
│   └──────────────────────┘                                         │
│              │                                                     │
│              ▼                                                     │
│   🔥  Grad-CAM Heatmap                                             │
│       (Visual explanation: WHY did the model decide that?)        │
│                                                                    │
└────────────────────────────────────────────────────────────────────┘
```

### 🔑 Key Contributions

| # | 🏅 Contribution |
|---|---|
| 1 | 📊 Comparative evaluation of **MobileNetV3**, **EfficientNet-B0**, and **ResNet-50** via transfer learning |
| 2 | 🌐 Systematic **robustness analysis** under **10 social media degradation conditions** (JPEG, blur, resize, noise) |
| 3 | 🔥 **Grad-CAM** visual explanations revealing *what* each model focuses on |
| 4 | 🔁 Fully reproducible framework using the publicly available **CIFAKE** dataset (CC0 license) |

---

## 🔍 Research Problem

### Why This Matters

```
┌──────────────────────────────────────────────────────────────────┐
│                   ⚠️  THE GROWING THREAT                         │
├──────────────────────────────────────────────────────────────────┤
│                                                                  │
│   🎨 Generative AI Tools         📱 Social Media Platforms        │
│   ┌─────────────────┐            ┌──────────────────────┐        │
│   │  Stable         │            │ 📘 Facebook           │        │
│   │  Diffusion      │ ──────────▶│ 💬 WhatsApp           │──▶ 💥 HARM │
│   │  DALL·E         │  fake imgs │ 🐦 Twitter/X          │  spreads  │
│   │  Midjourney     │            │ 🎵 TikTok             │  fast     │
│   └─────────────────┘            └──────────────────────┘        │
│           │                               │                      │
│           ▼                               ▼                      │
│  Photorealistic synthetic      Human eyes can no longer          │
│  images at zero cost           reliably detect fakes             │
│           │                               │                      │
│           └───────────────┬───────────────┘                      │
│                           ▼                                      │
│                  🤖 AUTOMATED DETECTION NEEDED                   │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

### 💥 Real-World Impact

| 🌍 Scenario | 📌 Harm |
|---|---|
| 🌋 Fake disaster images | Spread panic during real emergencies |
| 🗳️ Fabricated political imagery | Manipulate elections and public opinion |
| 📰 Synthetic news photographs | Destroy media credibility and public trust |
| 🎭 False context | Real images paired with completely misleading captions |
| 👤 Deepfake portraits | Damage reputations, enable fraud and harassment |

---

## ❓ Research Questions & Objectives

### 🔎 Research Questions

| 🏷️ ID | ❓ Question |
|---|---|
| **RQ1** | How accurately can pretrained CNN architectures distinguish authentic images from AI-generated images on the CIFAKE benchmark? |
| **RQ2** | Which architecture provides the best balance between detection accuracy and model efficiency? |
| **RQ3** | How do common social media image transformations (compression, blurring, resizing, noise) affect detection performance? |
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

## 📊 Dataset

### 🗂️ CIFAKE Dataset

```
┌────────────────────────────────────────────────────────────────┐
│                    📦  CIFAKE DATASET                          │
│         Bird & Lotfi (2024) — IEEE Access                      │
│  🔗 kaggle.com/datasets/birdy654/                              │
│     cifake-real-and-ai-generated-synthetic-images              │
├────────────────────────────────────────────────────────────────┤
│                                                                │
│   📷 REAL Images  (60,000)      🤖 FAKE Images  (60,000)       │
│   ┌───────────────────┐         ┌────────────────────┐         │
│   │  Source: CIFAR-10 │         │  Source: Stable    │         │
│   │  Authentic photos │         │  Diffusion v1.4    │         │
│   │  32 × 32 pixels   │         │  AI-generated      │         │
│   │  10 object classes│         │  Synthetic images  │         │
│   └───────────────────┘         └────────────────────┘         │
│                                                                │
│              🧮  Total: 120,000 images                         │
│              📜  License: CC0 (Public Domain)                  │
│                                                                │
└────────────────────────────────────────────────────────────────┘
```

### ✂️ Dataset Split

| 📂 Partition | 🔢 Size | 📊 Percentage | 🎯 Purpose |
|---|---|---|---|
| 🏋️ **Training** | 85,000 | 85% | Model learning |
| 🔧 **Validation** | 15,000 | 15% | Hyperparameter tuning |
| 🧪 **Test** | 20,000 | — | Final evaluation only (held-out) |
| 📦 **Total** | **120,000** | **100%** | — |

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
│               🏗️  COMPLETE FRAMEWORK ARCHITECTURE                    │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  📸 Input          🔄 Preprocessing      🧠 Feature         🎯 Output │
│  Image (224×224) ──▶  Normalize       ──▶  Extractor    ──▶  Classify │
│                       Augment             (Pretrained          2 cls  │
│                                           ImageNet)                  │
│                                               │                      │
│                                   ┌───────────┼───────────┐          │
│                                   │           │           │          │
│                             📱 Mobile    ⚡ Effic.   🏛️ Res-         │
│                              NetV3        NetB0      Net50           │
│                              ~2.5M        ~5.3M      ~25.6M params   │
│                                   │           │           │          │
│                                   └───────────┼───────────┘          │
│                                               │                      │
│                                    ┌──────────▼──────────┐           │
│                                    │  🎲 Softmax Output  │           │
│                                    └──────────┬──────────┘           │
│                                               │                      │
│                              ┌────────────────┼────────────────┐     │
│                              │                                 │     │
│                     ✅ REAL (class 1)               ❌ FAKE (class 0) │
│                     Confidence %                   Confidence %      │
│                              │                                 │     │
│                              └────────────────┬────────────────┘     │
│                                               │                      │
│                                    ┌──────────▼──────────┐           │
│                                    │  🔥 Grad-CAM        │           │
│                                    │  Visual Explanation │           │
│                                    │  (Why this result?) │           │
│                                    └─────────────────────┘           │
│                                                                      │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 🤖 Deep Learning Models

### 🔭 Model Comparison Overview

| 🤖 Model | 🔢 Parameters | 🏛️ Architecture | 💪 Strength | 🎯 Best Use |
|---|---|---|---|---|
| 📱 **MobileNetV3-Small** | ~2.5M | Depthwise separable convolutions | Lightweight, fast inference | Mobile / edge deployment |
| ⚡ **EfficientNet-B0** | ~5.3M | Compound scaling (depth + width + resolution) | Best accuracy-to-size ratio | General deployment |
| 🏛️ **ResNet-50** | ~25.6M | Deep residual learning with skip connections | Proven strong baseline | High-accuracy scenarios |

### 🔄 Transfer Learning Strategy

```
🌍 ImageNet Weights
   (1.2M images, 1000 classes)
              │
              │  📦 Transfer Learning
              ▼
   🧊 Pretrained Feature Extractor
      (frozen backbone — fast convergence)
              │
              ▼
   🔥 Fine-tune on CIFAKE
      (120K images, 2 classes: REAL / FAKE)
              │
   ┌──────────┼──────────┐
   │          │          │
📱 Mobile  ⚡ Effic.  🏛️ ResNet
  V3-Small   B0        -50
  Linear     Linear    Linear
 (1024→2)  (1280→2)  (2048→2)
```

---

## ⚙️ Training Configuration

| ⚙️ Parameter | 🔢 Value | 💡 Reason |
|---|---|---|
| 🔁 **Epochs** | 5 | Sufficient for convergence with pretrained weights |
| 📦 **Batch Size** | 64 | Optimal fit for T4 GPU 16GB VRAM |
| 🧮 **Optimizer** | Adam | Adaptive learning rate, fast and stable convergence |
| 📉 **Learning Rate** | 0.001 | Standard for transfer learning fine-tuning |
| 📊 **Scheduler** | StepLR (step=3, γ=0.1) | Reduces LR to prevent oscillation near optimum |
| 📐 **Loss Function** | CrossEntropyLoss | Standard for multi-class / binary classification |
| ⚡ **Hardware** | NVIDIA Tesla T4 (16GB) | Google Colab GPU |
| 🔥 **Framework** | PyTorch 2.6.0+cu124 | Deep learning framework |
| 🌱 **Random Seed** | 42 | Full reproducibility |

---

## 📈 Experimental Results

### 🏆 Model Performance on Clean Images

> **📊 TABLE 1 — Held-Out Test Set Performance (20,000 images)**

| 🤖 Model | 🎯 Accuracy | 🔬 Precision | 📡 Recall | 🏅 F1-Score | 📈 AUC-ROC |
|---|---|---|---|---|---|
| 📱 MobileNetV3-Small | 98.51% | 99.02% | 97.99% | 98.50% | 99.89% |
| ⚡ **EfficientNet-B0** | **98.61%** ✅ | **99.03%** ✅ | **98.18%** ✅ | **98.60%** ✅ | 99.88% |
| 🏛️ ResNet-50 | 96.99% | 97.02% | 96.96% | 96.99% | 99.57% |

> 🥇 **Winner: EfficientNet-B0** — Best accuracy (98.61%) and F1-score (98.60%) with only 5.3M parameters.

### 📊 Visual Performance Comparison

```
📊  Accuracy Comparison  (%)
════════════════════════════════════════════════════════

📱 MobileNetV3  │████████████████████████████████████▉│  98.51%
⚡ EfficientNet │█████████████████████████████████████│  98.61%  🥇 BEST
🏛️ ResNet-50    │██████████████████████████████████▉  │  96.99%
                └─────────────────────────────────────┘
                 94%        96%         98%       100%

📊  F1-Score Comparison  (%)
════════════════════════════════════════════════════════

📱 MobileNetV3  │████████████████████████████████████▉│  98.50%
⚡ EfficientNet │█████████████████████████████████████│  98.60%  🥇 BEST
🏛️ ResNet-50    │██████████████████████████████████▉  │  96.99%
                └─────────────────────────────────────┘
                 94%        96%         98%       100%

📊  AUC-ROC Comparison  (%)
════════════════════════════════════════════════════════

📱 MobileNetV3  │██████████████████████████████████████│ 99.89%  🥇 BEST
⚡ EfficientNet │██████████████████████████████████████│ 99.88%
🏛️ ResNet-50    │█████████████████████████████████████▌│ 99.57%
                └─────────────────────────────────────┘
                98.0%      98.5%       99.0%      100%
```

### 💡 Key Observations

| 🔎 Finding | 📌 Detail |
|---|---|
| ✅ All models > 96% accuracy | Transfer learning is highly effective for this task |
| 🥇 EfficientNet-B0 wins overall | Compound scaling optimally balances depth, width, and resolution |
| 📱 MobileNetV3 near-identical at 2.5M params | Best lightweight option for edge / mobile deployment |
| 🏛️ ResNet-50 slightly lower | 25.6M parameters need more epochs to fully converge |
| 📈 All AUC-ROC > 99.5% | Excellent discrimination across all classification thresholds |

---

## 🌐 Social Media Degradation Analysis

> 🧪 **Novel Contribution** — We test how well each detector holds up *after* an image has been shared on social media and undergone platform-specific processing.

### 🔨 Degradation Conditions Tested

```
📱  Social Media Image Transformations
════════════════════════════════════════════════════════════════

🗜️  JPEG Compression      Simulates: WhatsApp, Facebook, Telegram upload
    ├── Quality = 75      (light compression)
    ├── Quality = 50      (medium — Facebook default)
    └── Quality = 25      (heavy compression)

📏  Resizing              Simulates: Thumbnail generation by platforms
    ├── 112px → 224px     (moderate downsampling)
    └──  64px → 224px     (aggressive downsampling)

🌫️  Gaussian Blur         Simulates: Encoding / processing artifacts
    ├── Kernel 3×3        (mild blur)
    └── Kernel 5×5        (strong blur)

📡  Additive Noise        Simulates: Transmission / sensor noise
    ├── σ = 10            (light noise)
    └── σ = 25            (heavy noise)
```

### 📉 Degradation Results

> **📊 TABLE 2 — Detection Accuracy Under Social Media Degradation (EfficientNet-B0)**

| 🔨 Condition | 🎯 Accuracy | 📉 Drop | 🚦 Status |
|---|---|---|---|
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

🟢  ROBUST  (accuracy drop ≤ 2%)
    ├── JPEG compression Q=75, Q=50, Q=25
    └── Gaussian Blur 3×3
    ✅  Safe to deploy on platforms using JPEG upload compression
        (Facebook, WhatsApp, Telegram)

🟡  MINOR DROP  (drop ≤ 5%)
    ├── Resize to 112px  (−1.73%)
    └── Gaussian Blur 5×5  (−1.84%)
    ⚠️  Acceptable for most real-world conditions

🔴  SIGNIFICANT DROP  (drop > 5%)
    ├── Additive Noise σ=25  (−19.03%)
    ├── Resize to 64px       (−23.56%)
    └── Additive Noise σ=10  (−35.22%)  ← MOST DAMAGING
    ❌  Requires robustness-aware training (noise augmentation,
        super-resolution preprocessing)
```

### ⚡ Critical Finding

> 🔑 **JPEG compression does NOT damage detection** — the model stays reliable after WhatsApp/Facebook compression.
> However, **additive noise** and **aggressive downsampling** are severe threats.
> Even light Gaussian noise (σ=10) causes a 35% accuracy collapse.
> This calls for noise-augmented training in future work.

---

## 🔥 Grad-CAM Explainability

> Grad-CAM (**Gradient-weighted Class Activation Mapping**) answers *why* the model made a prediction by highlighting which pixels mattered most.

### ⚙️ How Grad-CAM Works

```
📸 Input Image
       │
       ▼
  🔄 Forward Pass through CNN
       │
       ▼
  📐 Compute gradient of class score
     with respect to final conv layer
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
  🔴 Red   = most influential region
  🔵 Blue  = least influential region
```

### 🔎 What the Model Focuses On

| 🖼️ Image Type | 🔥 Grad-CAM Activation Pattern |
|---|---|
| ❌ **FAKE (AI-generated)** | Textural inconsistencies, boundary artifacts, unnaturally uniform backgrounds characteristic of diffusion model outputs |
| ✅ **REAL (authentic photo)** | Natural high-frequency texture regions, organic edges, complex natural detail patches |

> 💡 **This explains the noise vulnerability** — Additive noise destroys the fine-grained texture signals the model relies on most. Aggressive resizing does the same by removing high-frequency detail.

---

## 🛠️ Technology Stack

### 📚 Core Libraries

| 📂 Category | 📦 Library | 🔢 Version | 🎯 Purpose |
|---|---|---|---|
| 🔥 **Deep Learning** | PyTorch | 2.6.0+cu124 | Model training and inference |
| 👁️ **Computer Vision** | Torchvision | 0.21.0+cu124 | Pretrained models, transforms |
| 🖼️ **Image Processing** | OpenCV | 5.1.0 | Degradation experiment operations |
| 📷 **Image Handling** | Pillow | 13.0.0 | Image loading and format conversion |
| 🔥 **Explainability** | pytorch-grad-cam | Latest | Grad-CAM heatmap visualization |
| 📊 **Metrics** | Scikit-learn | 1.9.1 | Accuracy, F1-Score, AUC-ROC |
| 🔢 **Numerical** | NumPy | 2.4.6 | Array and matrix operations |
| 📈 **Visualization** | Matplotlib | 3.11.2 | Graphs, training curves, charts |

### 💻 Hardware

| 🔧 Component | 📌 Specification |
|---|---|
| 🖥️ **CPU** | Intel Core i5 |
| 🧠 **RAM** | 16 GB |
| ⚡ **GPU (Local)** | NVIDIA GeForce RTX 3050 Laptop GPU (4GB VRAM) |
| ☁️ **GPU (Cloud)** | NVIDIA Tesla T4 (16GB VRAM) — Google Colab |
| 🔌 **CUDA Version** | 12.4 |
| 🐍 **Python** | 3.11.9 |
| 🪟 **OS** | Windows 11 |

---

## 📁 Project Structure

```
📂 D:\inssc2026\
│
├── 📄 README.md                            ← This file
│
├── 🖼️  01_sample_images.png               ← CIFAKE sample visualization (Figure 1)
├── 🖼️  03_mobilenet_curves.png            ← MobileNetV3 training curves
├── 🖼️  04_efficientnet_curves.png         ← EfficientNet-B0 training curves
├── 🖼️  04_efficientnet_curves1.png        ← EfficientNet-B0 curves (alt)
├── 🖼️  05_resnet_curves.png               ← ResNet-50 training curves
├── 🖼️  06_mobilenet_cm.png                ← MobileNetV3 confusion matrix
├── 🖼️  07_efficientnet_cm.png             ← EfficientNet-B0 confusion matrix
├── 🖼️  08_resnet_cm.png                   ← ResNet-50 confusion matrix
├── 🖼️  09_model_comparison1.png           ← Model comparison bar chart (Figure 2)
├── 🖼️  10_gradcam_visualization1.png      ← Grad-CAM heatmaps (Figure 6)
├── 🖼️  11_degradation_chart1.png          ← Degradation results chart (Figure 5)
│
├── 📑 INSSC2026_Presentation_.pdf         ← Conference presentation (PDF)
├── 📊 INSSC2026_Presentation_.pptx        ← Conference presentation (PPTX)
└── 📄 INSSC_2026_Paper_REVISED.pdf        ← ✅ Final revised paper (PDF)
```

### 📌 Key Files at a Glance

| 📄 File | 🎯 Purpose |
|---|---|
| `INSSC_2026_Paper_REVISED.pdf` | ✅ Final submission-ready paper |
| `INSSC2026_Presentation_.pptx` | Conference presentation slides |
| `10_gradcam_visualization1.png` | Grad-CAM heatmap figure (Figure 6 in paper) |
| `11_degradation_chart1.png` | Social media robustness chart (Figure 5) |
| `09_model_comparison1.png` | Model accuracy comparison chart (Figure 2) |

---

## 🚀 How to Reproduce

### Step 1 — 🛠️ Environment Setup

```bash
# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate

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

### Step 3 — 📦 Download Dataset

```bash
# Option A — Kaggle CLI
kaggle datasets download -d birdy654/cifake-real-and-ai-generated-synthetic-images
unzip cifake*.zip -d ./cifake

# Option B — Browser download
# https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images
```

**Expected folder structure:**
```
cifake/
├── train/
│   ├── REAL/   (50,000 images)
│   └── FAKE/   (50,000 images)
└── test/
    ├── REAL/   (10,000 images)
    └── FAKE/   (10,000 images)
```

### Step 4 — 🏋️ Run Training Notebook

Open `INSSC_2026_Training.ipynb` and run all cells in sequence:

| 🔢 Cell | ⚙️ Action | ⏱️ Estimated Time |
|---|---|---|
| Cell 1 | Environment verification | < 1 min |
| Cell 2 | Dataset verification | < 1 min |
| Cell 3 | Load & prepare data loaders | 2–3 min |
| Cell 4 | Define model architectures + helper functions | < 1 min |
| Cell 5 | Pre-training checklist | < 1 min |
| Cell 6 | 🏋️ Train MobileNetV3 | ~15–20 min |
| Cell 7 | 🏋️ Train EfficientNet-B0 | ~20–25 min |
| Cell 8 | 🏋️ Train ResNet-50 | ~25–30 min |
| Cell 9 | 📊 Comparison table + bar chart | 2–3 min |
| Cell 10 | 🔥 Grad-CAM visualization | 3–5 min |
| Cell 11 | 🌐 Degradation experiments (10 conditions) | 10–15 min |
| Cell 12 | 📋 Final summary + download artifacts | 1–2 min |

> ⏱️ **Total estimated training time: ~90–110 minutes on T4 GPU**

### Step 5 — 📦 Expected Outputs

```
✅ MobileNetV3_best.pth             trained model weights
✅ EfficientNet_best.pth             trained model weights
✅ ResNet50_best.pth                 trained model weights
✅ 01_sample_images.png              Figure 1 — dataset samples
✅ 03_mobilenet_curves.png           MobileNetV3 training curves
✅ 04_efficientnet_curves.png        EfficientNet-B0 training curves
✅ 07_efficientnet_cm.png            Confusion matrix — best model
✅ 09_model_comparison.png           Figure 2 — model comparison
✅ 10_gradcam_visualization.png      Figure 6 — Grad-CAM heatmaps
✅ 11_degradation_chart.png          Figure 5 — degradation chart
✅ TABLE1_model_comparison.txt       Table IV numbers
✅ TABLE2_degradation_results.txt    Table V numbers
```

---

## 📝 Paper & Citation

### 📄 Paper Information

| 📌 Field | 📋 Detail |
|---|---|
| 📰 **Title** | AI-Generated Image Detection: A Deep Learning Framework for Visual Misinformation Analysis on Social Media |
| 👥 **Authors** | Shyam Kishor Sah, Pandit Dhananjay, Nitika K. Yadav, Amit K. Shrivastava |
| 🏛️ **Conference** | INSSC 2026 — Indo–Nepal Social Science Conference |
| 📍 **Venue** | ACEM, Kathmandu, Nepal |
| 📅 **Date** | December 18–20, 2026 |
| 📐 **Format** | IEEE Citation · Single Column · A4 · TNR 12pt · 1.5 spacing |
| 📏 **Length** | ~4,800 words · 5 tables · 6 figures · 25 references |
| 🔑 **Keywords** | AI-generated image detection, deep learning, visual misinformation, CNN, transfer learning, Grad-CAM |

### 🗂️ Paper Structure

```
📄  PAPER STRUCTURE  (INSSC_2026_Paper_REVISED.pdf)
════════════════════════════════════════════════════════════════════
            📝  Abstract  (250 words)
            🔑  Keywords  (6)
                    │
            ├── 1   Introduction
            │       ├── A. Background and Motivation
            │       ├── B. Problem Statement
            │       ├── C. Research Gap
            │       ├── D. Research Questions  (RQ1–RQ4)
            │       ├── E. Research Objectives  (O1–O4)
            │       ├── F. Contributions  (4 points)
            │       └── G. Organisation of the Paper
            │
            ├── 2   Literature Review
            │       ├── A. AI-Generated Images & Misinformation
            │       ├── B. Deep Learning for Image Classification
            │       ├── C. AI-Generated Image Detection Methods
            │       ├── D. Explainability with Grad-CAM
            │       ├── E. Robustness Under Degradation
            │       └── F. Research Gap  (TABLE I)
            │
            ├── 3   Research Methodology
            │       ├── A. Research Design
            │       ├── B. Dataset  (TABLE II)
            │       ├── C. Preprocessing & Augmentation
            │       ├── D. Model Architectures  (TABLE III)
            │       ├── E. Training Configuration
            │       ├── F. Evaluation Metrics  (Eq. 1–2)
            │       ├── G. Social Media Degradation Protocol
            │       └── H. Explainability Method
            │
            ├── 4   Results & Findings
            │       ├── A. Sample Dataset Visualisation  (Fig. 1)
            │       ├── B. Overall Model Performance  (TABLE IV)
            │       ├── C. Model Performance Comparison  (Fig. 2)
            │       ├── D. Training Convergence  (Fig. 3)
            │       ├── E. Confusion Matrix Analysis  (Fig. 4)
            │       ├── F. Social Media Degradation  (TABLE V + Fig. 5)
            │       └── G. Explainability Analysis  (Fig. 6)
            │
            ├── 5   Discussion
            │       ├── A. Interpretation of Model Performance
            │       ├── B. Comparison with Prior Studies
            │       ├── C. Robustness Findings & Implications
            │       └── D. Grad-CAM Interpretability
            │
            ├── 6   Conclusion
            │
            ├── 7   Implications & Recommendations
            │
            ├── 8   Limitations & Future Research
            │       ├── A. Limitations  (7 points)
            │       └── B. Future Research Directions  (8 directions)
            │
            ├── 📚  References  [1]–[25]  (IEEE format, 8pt TNR)
            └── 🙏  Acknowledgment
```

### 🔑 Key References

| # | 📚 Reference | 🎯 Relevance |
|---|---|---|
| [1] | Rombach et al. (2022) — Stable Diffusion | Foundation of AI image generation used in CIFAKE |
| [2] | Vosoughi et al. (2018) — Spread of fake news | Misinformation motivation and scale |
| [8] | Selvaraju et al. (2017) — Grad-CAM | Explainability method used in this paper |
| [9] | Bird & Lotfi (2024) — CIFAKE | **Primary dataset for all experiments** |
| [13] | He et al. (2016) — ResNet | ResNet-50 architecture used |
| [14] | Tan & Le (2019) — EfficientNet | EfficientNet-B0 architecture used |
| [15] | Howard et al. (2019) — MobileNetV3 | MobileNetV3-Small architecture used |
| [21] | Sah et al. (2026) — ICOIICS paper | Authors' prior published work (self-citation) |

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

## 🏆 Key Findings & Conclusions

```
╔═══════════════════════════════════════════════════════════════════╗
║                  🏆  KEY FINDINGS AT A GLANCE                    ║
╠═══════════════════════════════════════════════════════════════════╣
║                                                                   ║
║  🥇  EfficientNet-B0  —  BEST OVERALL MODEL                      ║
║      ├── 🎯 Accuracy   :  98.61%   (highest)                     ║
║      ├── 🏅 F1-Score   :  98.60%   (highest)                     ║
║      ├── 🔬 Precision  :  99.03%   (highest)                     ║
║      ├── 📡 Recall     :  98.18%                                 ║
║      └── 📈 AUC-ROC    :  99.88%                                 ║
║                                                                   ║
║  🥈  MobileNetV3  —  BEST LIGHTWEIGHT MODEL                      ║
║      ├── 🎯 Accuracy   :  98.51%   (comparable to EfficientNet)  ║
║      ├── 🔢 Parameters :  ~2.5M    (5× fewer than EfficientNet)  ║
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
║      Model focuses on texture inconsistencies and                ║
║      boundary artifacts in AI-generated images.                  ║
║      Noise destroys these features → accuracy collapses.        ║
║                                                                   ║
╚═══════════════════════════════════════════════════════════════════╝
```

### 🧩 Practical Implications

| 👥 Stakeholder | 💡 Implication |
|---|---|
| 🏢 **Platform operators** | Framework survives JPEG compression — deployable on Facebook, WhatsApp content moderation pipelines |
| 🔍 **Fact-checkers** | Grad-CAM provides transparent visual evidence to support (not replace) human verification |
| 🔬 **Researchers** | Noise and aggressive resizing robustness gaps need noise-augmented training strategies |
| 🏛️ **Policymakers** | AI detection must complement media literacy education — not replace critical thinking |

### 🚫 Limitations & 🔭 Future Work

| ❌ Current Limitation | ➡️ Future Direction |
|---|---|
| CIFAKE uses only 32×32px images | Evaluate on GenImage (high-resolution dataset) |
| Single generator: Stable Diffusion only | Test cross-generator generalization (DALL·E, Midjourney) |
| Only 5 training epochs | Extended training with learning rate scheduling |
| No real social-media-collected data | Collect actual Facebook / WhatsApp shared images |
| Grad-CAM is post-hoc explanation only | Explore inherently interpretable architectures |
| No multi-modal verification | Combine image detection with text claim verification |
| Limited to binary classification | Extend to multi-class (which generator produced the image?) |
| No real-time inference benchmark | Deploy and benchmark on edge devices (Raspberry Pi, phones) |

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

## 📌 Quick Reference Card

<div align="center">

| 📌 Item | 📋 Value |
|---|---|
| 🥇 **Best model** | EfficientNet-B0 |
| 🎯 **Best accuracy** | 98.61% |
| 📦 **Dataset** | CIFAKE (120,000 images, CC0) |
| ⏱️ **Training time** | ~90–110 min on T4 GPU |
| 🌐 **Robustness** | ✅ Strong vs JPEG · ❌ Weak vs noise |
| 📄 **Final paper** | `INSSC_2026_Paper_REVISED.pdf` |
| 📊 **Presentation** | `INSSC2026_Presentation_.pptx` |
| 🏛️ **Conference** | INSSC 2026, ACEM Kathmandu |
| 📅 **Conference dates** | December 18–20, 2026 |
| 📐 **Paper format** | IEEE · A4 · TNR 12pt · 1.5 spacing |
| 📚 **Citations** | 25 IEEE-format references |
| 🌱 **Seed** | 42 (fully reproducible) |
| 🎓 **Institution** | NCIT, Lalitpur, Nepal |

</div>

---

<div align="center">

---

🎓 **Department of Computer Engineering**
🏫 **Nepal College of Information Technology (NCIT), Lalitpur, Nepal**

---

*Submitted to the Indo–Nepal Social Science Conference (INSSC 2026)*
*All experiments are reproducible with random seed 42.*

---

</div>
