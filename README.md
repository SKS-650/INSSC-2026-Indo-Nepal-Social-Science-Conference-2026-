# 🧠 AI-Generated Image Detection
## A Deep Learning Framework for Visual Misinformation Analysis on Social Media

<div align="center">

![Conference](https://img.shields.io/badge/Conference-INSSC%202026-blue?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.11.9-yellow?style=for-the-badge&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0+cu124-orange?style=for-the-badge&logo=pytorch)
![GPU](https://img.shields.io/badge/GPU-NVIDIA%20RTX%203050-76b900?style=for-the-badge&logo=nvidia)

</div>

---

## 📋 Table of Contents

1. [Project Overview](#-project-overview)
2. [Conference Details](#-conference-details)
3. [Authors](#-authors)
4. [Research Problem](#-research-problem)
5. [Research Questions & Objectives](#-research-questions--objectives)
6. [Dataset](#-dataset)
7. [System Architecture](#-system-architecture)
8. [Deep Learning Models](#-deep-learning-models)
9. [Training Configuration](#-training-configuration)
10. [Experimental Results](#-experimental-results)
11. [Social Media Degradation Analysis](#-social-media-degradation-analysis)
12. [Grad-CAM Explainability](#-grad-cam-explainability)
13. [Technology Stack](#-technology-stack)
14. [Project Structure](#-project-structure)
15. [How to Reproduce](#-how-to-reproduce)
16. [Paper & Citations](#-paper--citations)
17. [Key Findings & Conclusions](#-key-findings--conclusions)

---

## 🎯 Project Overview

This research project presents a **deep learning framework** for detecting AI-generated images to support visual misinformation analysis on social media platforms. As generative AI tools like Stable Diffusion, DALL·E, and Midjourney become increasingly capable of producing photorealistic images, the risk of AI-generated visual misinformation spreading across Facebook, WhatsApp, and Twitter has grown significantly.

```
┌─────────────────────────────────────────────────────────────────┐
│                      RESEARCH GOAL                              │
│                                                                 │
│   Input Image (from Social Media)                               │
│           │                                                     │
│           ▼                                                     │
│   ┌───────────────────┐                                        │
│   │  Deep Learning    │  ──→  REAL (authentic photograph)      │
│   │  Framework        │  ──→  FAKE (AI-generated image)        │
│   └───────────────────┘                                        │
│           │                                                     │
│           ▼                                                     │
│   Grad-CAM Visual Explanation (Why did it decide that?)        │
└─────────────────────────────────────────────────────────────────┘
```

### 🔑 Key Contributions

| # | Contribution |
|---|---|
| 1 | Comparative evaluation of **MobileNetV3**, **EfficientNet-B0**, and **ResNet-50** using transfer learning |
| 2 | Systematic **robustness analysis** under 10 social media degradation conditions |
| 3 | **Grad-CAM** visual explanations of model decision-making |
| 4 | Reproducible framework using the publicly available **CIFAKE dataset** |

---

## 🏛️ Conference Details

```
╔══════════════════════════════════════════════════════════════╗
║          INDO–NEPAL SOCIAL SCIENCE CONFERENCE 2026           ║
║                     (INSSC 2026)                             ║
╠══════════════════════════════════════════════════════════════╣
║  Theme   : From Interdisciplinary Sciences to Engineering    ║
║            and Management                                    ║
║  Dates   : 18–20 December 2026                              ║
║  Venue   : Advanced College of Engineering and Management   ║
║            (ACEM), Kathmandu, Nepal                         ║
║  Mode    : Hybrid (Online + Offline)                        ║
╠══════════════════════════════════════════════════════════════╣
║  Organised by  : ACEM, Kathmandu (Tribhuvan University)     ║
║  Knowledge     : Dept. of Business Administration,          ║
║  Partner         Assam University, Silchar, India           ║
╠══════════════════════════════════════════════════════════════╣
║  Paper Theme   : Theme 5 — Technology, Engineering,         ║
║                  Economy & Social Impact                    ║
║                  (AI, Cyber Security, Smart Societies)      ║
║                  Theme 7 — Literature, Culture, Identity    ║
║                  (Deepfakes, Challenge of Truth)            ║
╠══════════════════════════════════════════════════════════════╣
║  Format  : IEEE Citation, Times New Roman 12pt, 1.5 spacing ║
║  Length  : Min 5 pages / 2,500 words (Applied Sciences)    ║
║  Actual  : ~4,800 words, 8+ sections, 5 tables, 6 figures  ║
╚══════════════════════════════════════════════════════════════╝
```

### 📅 Important Dates

| Event | Date |
|---|---|
| Abstract Submission Deadline | November 30, 2026 |
| Full Paper Submission | December 1–5, 2026 |
| Review & Revision | December 3–4, 2026 |
| Acceptance Notification | December 5, 2026 |
| Registration Deadline (Nepal) | December 7, 2026 |
| Conference | **December 18–20, 2026** |

---

## 👨‍💻 Authors

| Author | Email | Institution |
|---|---|---|
| **Shyam Kishor Sah** | shyam.231339@ncit.edu.np | Nepal College of Information Technology |
| **Pandit Dhananjay** | pandit.231328@ncit.edu.np | Nepal College of Information Technology |
| **Nitika K. Yadav** | nitika.231325@ncit.edu.np | Nepal College of Information Technology |
| **Amit K. Shrivastava** | amit.shrivastava@ncit.edu.np | Nepal College of Information Technology |

**Department:** Computer Engineering
**Institution:** Nepal College of Information Technology, Lalitpur, Nepal

---

## 🔍 Research Problem

### Why This Research Matters

```
THE PROBLEM
═══════════

  Generative AI Tools          Social Media Platforms
  ┌──────────────┐             ┌──────────────────────┐
  │ Stable       │             │ Facebook             │
  │ Diffusion    │──generates──│ WhatsApp             │──spreads──▶ HARM
  │ DALL·E       │ fake images │ Twitter/X            │   fast
  │ Midjourney   │             │ TikTok               │
  └──────────────┘             └──────────────────────┘
         │                              │
         ▼                              ▼
  Photorealistic           Human eyes can no longer
  synthetic images         reliably detect fakes
         │                              │
         └──────────────┬───────────────┘
                        ▼
              AUTOMATED DETECTION NEEDED
```

### Real-World Impact

- 🌋 **Fake disaster images** spreading panic during real emergencies
- 🗳️ **Fabricated political imagery** influencing public opinion
- 📰 **Synthetic news photographs** undermining media credibility
- ⚠️ **False context** — real images used with misleading captions

---

## ❓ Research Questions & Objectives

### Research Questions

| ID | Question |
|---|---|
| **RQ1** | How accurately can pretrained CNN architectures distinguish authentic images from AI-generated images on the CIFAKE benchmark? |
| **RQ2** | Which architecture provides the best balance between detection accuracy and model efficiency? |
| **RQ3** | How do common social media image transformations affect detection performance? |
| **RQ4** | Can Grad-CAM visualizations provide interpretable evidence of model decision-making? |

### Research Objectives

```
General Objective
└── Develop and evaluate a deep learning framework for AI-generated
    image detection with emphasis on social media robustness

Specific Objectives
├── O1: Evaluate ResNet-50, EfficientNet-B0, MobileNetV3 on CIFAKE
│       using transfer learning from ImageNet weights
├── O2: Compare model performance on accuracy, precision, recall,
│       F1-score, and AUC-ROC on held-out test set
├── O3: Assess detection robustness under 10 social media
│       degradation conditions
└── O4: Apply Grad-CAM to provide visual explanations of
        model predictions
```

---

## 📊 Dataset

### CIFAKE Dataset

```
┌─────────────────────────────────────────────────────────────┐
│                    CIFAKE DATASET                           │
│         Bird & Lotfi (2024) — IEEE Access                  │
│  🔗 kaggle.com/datasets/birdy654/                          │
│     cifake-real-and-ai-generated-synthetic-images          │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│   REAL images (60,000)       FAKE images (60,000)          │
│   ┌──────────────────┐       ┌──────────────────┐          │
│   │ Source: CIFAR-10 │       │ Source: Stable   │          │
│   │ Authentic photos │       │ Diffusion v1.4   │          │
│   │ 32×32 pixels     │       │ AI-generated     │          │
│   └──────────────────┘       └──────────────────┘          │
│            Total: 120,000 images                           │
├─────────────────────────────────────────────────────────────┤
│  License: CC0 (Public Domain)                              │
└─────────────────────────────────────────────────────────────┘
```

### Dataset Split

| Partition | Size | Percentage | Purpose |
|---|---|---|---|
| **Training** | 85,000 | 85% | Model training |
| **Validation** | 15,000 | 15% | Hyperparameter tuning |
| **Test** | 20,000 | — | Final evaluation only |
| **Total** | **120,000** | — | — |

### Preprocessing Pipeline

```
Raw Image (32×32)
      │
      ▼
┌─────────────────┐
│ Resize to       │   224×224 pixels (CNN input requirement)
│ 224×224         │
└────────┬────────┘
         │
    ┌────┴────┐
    │         │
Training    Test/Val
    │         │
    ▼         ▼
Random      Normalize
HFlip       only
+Rotate     (no augment)
+ColorJitter
+Normalize
    │         │
    └────┬────┘
         ▼
  ImageNet Normalization
  mean=[0.485,0.456,0.406]
  std =[0.229,0.224,0.225]
```

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                   COMPLETE FRAMEWORK ARCHITECTURE                   │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  Input                                                              │
│  Image    ──▶  Preprocessing  ──▶  CNN Feature    ──▶  Classifier  │
│  (224×224)     (Normalize,         Extractor           (Linear,    │
│               Augment)         (Pretrained on          2 classes)  │
│                                 ImageNet)                           │
│                                      │                             │
│                              ┌───────┼───────┐                     │
│                              │       │       │                     │
│                         MobileNet  Effic.  ResNet                  │
│                          V3-Small   B0      -50                    │
│                              │       │       │                     │
│                              └───────┼───────┘                     │
│                                      │                             │
│                              ┌───────▼───────┐                     │
│                              │  Softmax      │                     │
│                              │  Output       │                     │
│                              └───────┬───────┘                     │
│                                      │                             │
│                         ┌────────────┼────────────┐               │
│                         │                         │               │
│                    REAL (class 1)          FAKE (class 0)         │
│                    Confidence %            Confidence %           │
│                                                                     │
│                              │                                      │
│                              ▼                                      │
│                       Grad-CAM Heatmap                             │
│                   (Visual Explanation of                           │
│                    model decision)                                 │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 🤖 Deep Learning Models

### Model Comparison Overview

| Model | Parameters | Architecture | Strength | Use Case |
|---|---|---|---|---|
| **MobileNetV3-Small** | ~2.5M | Depthwise separable convolutions | Lightweight, fast inference | Mobile/edge deployment |
| **EfficientNet-B0** | ~5.3M | Compound scaling (depth+width+resolution) | Best accuracy/efficiency | General deployment |
| **ResNet-50** | ~25.6M | Deep residual learning with skip connections | Strong baseline | High-accuracy scenarios |

### Transfer Learning Strategy

```
ImageNet Weights (1.2M images, 1000 classes)
              │
              │  Transfer Learning
              ▼
   Pretrained Feature Extractor (frozen initially)
              │
              ▼
   Fine-tune on CIFAKE (120K images, 2 classes)
              │
   ┌──────────┼──────────┐
   │          │          │
MobileV3   EffNet   ResNet50
classifier[3] classifier[1]   fc
Linear(1024,2) Linear(1280,2) Linear(2048,2)
```

---

## ⚙️ Training Configuration

| Parameter | Value | Reason |
|---|---|---|
| **Epochs** | 5 | Sufficient for convergence with pretrained weights |
| **Batch Size** | 64 | Fits in T4 GPU 16GB VRAM |
| **Optimizer** | Adam | Adaptive learning rate, fast convergence |
| **Learning Rate** | 0.001 | Standard for transfer learning fine-tuning |
| **Scheduler** | StepLR (step=3, γ=0.1) | Reduces LR to prevent oscillations |
| **Loss Function** | CrossEntropyLoss | Standard for binary classification |
| **Hardware** | NVIDIA Tesla T4 (16GB) | Google Colab GPU |
| **Framework** | PyTorch 2.6.0+cu124 | Deep learning framework |
| **Random Seed** | 42 | Reproducibility |

---

## 📈 Experimental Results

### Model Performance on Clean Images

> **TABLE 1: Held-Out Test Set Performance (20,000 images)**

| Model | Accuracy | Precision | Recall | F1-Score | AUC-ROC |
|---|---|---|---|---|---|
| MobileNetV3-Small | 98.51% | 99.02% | 97.99% | 98.50% | 99.89% |
| **EfficientNet-B0** | **98.61%** | **99.03%** | **98.18%** | **98.60%** | **99.88%** |
| ResNet-50 | 96.99% | 97.02% | 96.96% | 96.99% | 99.57% |

> 🏆 **Winner: EfficientNet-B0** — Highest accuracy (98.61%) and F1-score (98.60%)

### Performance Visualization

```
Accuracy Comparison (%)
════════════════════════

MobileNetV3  ████████████████████████████████████████ 98.51%
EfficientNet ████████████████████████████████████████ 98.61% ⬅ BEST
ResNet-50    ████████████████████████████████████████ 96.99%
             94%        96%        98%        100%

F1-Score Comparison (%)
════════════════════════

MobileNetV3  ████████████████████████████████████████ 98.50%
EfficientNet ████████████████████████████████████████ 98.60% ⬅ BEST
ResNet-50    ████████████████████████████████████████ 96.99%
             94%        96%        98%        100%
```

### Key Observations

| Finding | Detail |
|---|---|
| All models > 96% accuracy | Transfer learning is highly effective for this task |
| EfficientNet best overall | Compound scaling optimally balances depth, width, resolution |
| MobileNetV3 near-best at 2.5M params | Best lightweight option for deployment |
| ResNet-50 slightly lower | Larger model (25.6M params) needs more epochs to converge |
| All AUC-ROC > 99.5% | Excellent discriminative ability across all thresholds |

---

## 🌐 Social Media Degradation Analysis

This is the **novel contribution** of this paper — testing how well the detector works *after* images have been shared on social media.

### Degradation Conditions Tested

```
Social Media Image Transformations
════════════════════════════════════

JPEG Compression     Simulates: WhatsApp, Facebook, Telegram upload
├── Quality = 75    (light compression)
├── Quality = 50    (medium compression — Facebook default)
└── Quality = 25    (heavy compression)

Resizing             Simulates: Thumbnail generation by platforms
├── 112px → 224px   (moderate downsampling)
└── 64px → 224px    (aggressive downsampling)

Gaussian Blur        Simulates: Processing artifacts
├── Kernel 3×3      (mild blur)
└── Kernel 5×5      (strong blur)

Additive Noise       Simulates: Transmission / sensor noise
├── σ = 10          (light noise)
└── σ = 25          (heavy noise)
```

### Degradation Results

> **TABLE 2: Detection Accuracy Under Social Media Degradation (EfficientNet-B0)**

| Condition | Accuracy | Drop | Status |
|---|---|---|---|
| **Original (Baseline)** | **98.61%** | — | 🟢 Baseline |
| JPEG Quality = 75 | 98.59% | −0.02% | 🟢 Robust |
| JPEG Quality = 50 | 98.80% | +0.19% | 🟢 Robust |
| JPEG Quality = 25 | 98.75% | +0.14% | 🟢 Robust |
| Gaussian Blur 3×3 | 98.33% | −0.28% | 🟢 Robust |
| Resize to 112px | 96.88% | −1.73% | 🟡 Minor Drop |
| Gaussian Blur 5×5 | 96.77% | −1.84% | 🟡 Minor Drop |
| Additive Noise σ=25 | 79.58% | −19.03% | 🔴 Significant |
| Resize to 64px | 75.05% | −23.56% | 🔴 Significant |
| **Additive Noise σ=10** | **63.39%** | **−35.22%** | 🔴 **Severe** |

### Robustness Summary

```
Robustness Spectrum
═══════════════════════════════════════════════════════════

🟢 ROBUST (drop ≤ 2%)
   JPEG compression at all quality levels (Q=75, 50, 25)
   Gaussian Blur 3×3
   → Safe for platforms using JPEG upload compression

🟡 MINOR DROP (drop ≤ 5%)
   Resize to 112px  (-1.73%)
   Gaussian Blur 5×5 (-1.84%)
   → Acceptable for most real-world conditions

🔴 SIGNIFICANT DROP (drop > 5%)
   Noise σ=25  (-19.03%)
   Resize 64px (-23.56%)
   Noise σ=10  (-35.22%)  ← MOST DAMAGING
   → Needs robustness-aware training to fix
```

### Critical Finding

> ⚡ **JPEG compression does NOT damage detection** — the model remains reliable even after WhatsApp/Facebook compression. However, **additive noise** and **aggressive downsampling** are severe threats that require robustness-aware training strategies.

---

## 🔥 Grad-CAM Explainability

Grad-CAM (Gradient-weighted Class Activation Mapping) was applied to explain **why** the model made each prediction.

### How Grad-CAM Works

```
Input Image
    │
    ▼
Forward Pass through CNN
    │
    ▼
Compute gradient of class score
w.r.t. final convolutional layer
    │
    ▼
Weight feature maps by gradients
    │
    ▼
Generate heatmap
    │
    ▼
Overlay on original image
    │
    ▼
Red regions = most influential to prediction
Blue regions = least influential
```

### What the Model Focuses On

| Image Type | Grad-CAM Activation Pattern |
|---|---|
| **FAKE (AI-generated)** | Textural inconsistencies, boundary artifacts, uniform backgrounds characteristic of diffusion outputs |
| **REAL (authentic)** | Natural texture features, high-frequency detail regions, natural edges |

> 💡 This explains why **aggressive resizing destroys detection** — it removes the fine-grained texture features the model most relies on.

---

## 🛠️ Technology Stack

### Core Libraries

| Category | Library | Version | Purpose |
|---|---|---|---|
| **Deep Learning** | PyTorch | 2.6.0+cu124 | Model training & inference |
| **Computer Vision** | Torchvision | 0.21.0+cu124 | Pretrained models, transforms |
| **Image Processing** | OpenCV | 5.1.0 | Degradation experiments |
| **Image Handling** | Pillow | 13.0.0 | Image loading and saving |
| **Explainability** | pytorch-grad-cam | Latest | Grad-CAM visualization |
| **Metrics** | Scikit-learn | 1.9.1 | Accuracy, F1, AUC-ROC |
| **Numerical** | NumPy | 2.4.6 | Array operations |
| **Visualization** | Matplotlib | 3.11.2 | Graphs and charts |

### Hardware

| Component | Specification |
|---|---|
| **CPU** | Intel Core i5 |
| **RAM** | 16 GB |
| **GPU (Local)** | NVIDIA GeForce RTX 3050 Laptop GPU (4GB VRAM) |
| **GPU (Cloud)** | NVIDIA Tesla T4 (16GB VRAM) — Google Colab |
| **CUDA Version** | 12.4 |
| **Python** | 3.11.9 |
| **OS** | Windows 11 |

---

## 📁 Project Structure

```
H:\INSSC2026\
│
├── 📄 README.md                          ← This file
├── 🐍 generate_paper.py                  ← Paper generation script
│
└── 📂 INSSC_2026_Results\
    │
    ├── 🖼️  Figures (Training)
    │   ├── 01_sample_images.png           ← CIFAKE sample visualization
    │   ├── 03_mobilenet_curves.png        ← MobileNetV3 training curves
    │   ├── 04_efficientnet_curves.png     ← EfficientNet-B0 training curves
    │   ├── 05_resnet_curves.png           ← ResNet-50 training curves
    │   ├── 06_mobilenet_cm.png            ← MobileNetV3 confusion matrix
    │   ├── 07_efficientnet_cm.png         ← EfficientNet-B0 confusion matrix
    │   ├── 08_resnet_cm.png               ← ResNet-50 confusion matrix
    │   ├── 09_model_comparison.png        ← Model comparison bar chart
    │   ├── 10_gradcam_visualization.png   ← Grad-CAM heatmaps
    │   └── 11_degradation_chart.png       ← Degradation experiment chart
    │
    ├── 📊 Results (Text)
    │   ├── TABLE1_model_comparison.txt    ← Model performance table
    │   └── TABLE2_degradation_results.txt ← Degradation results table
    │
    ├── 🤖 Trained Models
    │   ├── MobileNetV3_best.pth           ← MobileNetV3 weights
    │   ├── EfficientNet_best.pth          ← EfficientNet-B0 weights
    │   └── ResNet50_best.pth              ← ResNet-50 weights
    │
    ├── 📓 Notebook
    │   └── INSSC_2026_Training.ipynb     ← Complete training notebook
    │
    ├── 📄 Papers (Versions)
    │   ├── INSSC_2026_Paper.docx          ← Initial draft
    │   ├── INSSC_2026_Final_Paper.docx    ← Version 1
    │   ├── INSSC_2026_Final_Paper_v2.docx ← Version 2
    │   ├── INSSC_2026_Final_Paper_v3.docx ← Version 3
    │   ├── INSSC_2026_Final_Paper_v4.docx ← Version 4
    │   └── papers\
    │       ├── INSSC_2026_Final_Paper.docx         ← IEEE style draft
    │       ├── INSSC_2026_Final_Paper_FIXED.docx   ← ✅ FINAL PAPER
    │       ├── INSSC_2026_Final_Paper_FIXED.pdf    ← ✅ FINAL PDF
    │       └── ICOIICS_224_Camera_Ready.docx       ← Reference paper
    │
    └── 📋 Conference Material
        └── 1796268708519-IndoNepal_Conference_Brochure.pdf
```

### 📌 Final Paper Location

```
✅ H:\INSSC2026\INSSC_2026_Results\papers\INSSC_2026_Final_Paper_FIXED.docx
✅ H:\INSSC2026\INSSC_2026_Results\papers\INSSC_2026_Final_Paper_FIXED.pdf
```

---

## 🚀 How to Reproduce

### Step 1 — Environment Setup

```bash
# Create virtual environment
python -m venv venv
venv\Scripts\activate

# Install PyTorch with CUDA 12.4
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# Install other dependencies
pip install opencv-python pillow matplotlib numpy pandas scikit-learn grad-cam jupyter
```

### Step 2 — Verify GPU

```python
import torch
print(torch.cuda.is_available())       # Should print: True
print(torch.cuda.get_device_name(0))   # Should print: NVIDIA GeForce RTX 3050
print(torch.__version__)               # Should print: 2.6.0+cu124
```

### Step 3 — Download Dataset

```bash
# Option A: Kaggle API
kaggle datasets download -d birdy654/cifake-real-and-ai-generated-synthetic-images
unzip cifake*.zip -d ./cifake

# Option B: Direct download from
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

### Step 4 — Run Training

Open `INSSC_2026_Training.ipynb` and run all cells in order:

| Cell | Action | Time |
|---|---|---|
| Cell 1 | Environment verification | < 1 min |
| Cell 2 | Dataset verification | < 1 min |
| Cell 3 | Load & prepare data | 2–3 min |
| Cell 4 | Define models + functions | < 1 min |
| Cell 5 | Pre-training checklist | < 1 min |
| Cell 6 | Train MobileNetV3 | ~15–20 min |
| Cell 7 | Train EfficientNet-B0 | ~20–25 min |
| Cell 8 | Train ResNet-50 | ~25–30 min |
| Cell 9 | Comparison table + graph | 2–3 min |
| Cell 10 | Grad-CAM visualization | 3–5 min |
| Cell 11 | Degradation experiments | 10–15 min |
| Cell 12 | Final summary + download | 1–2 min |

**Total estimated time: ~90–110 minutes**

### Step 5 — Expected Outputs

After training completes, the following files will be in your results directory:

```
✅ MobileNetV3_best.pth           (trained model weights)
✅ EfficientNet_best.pth           (trained model weights)
✅ ResNet50_best.pth               (trained model weights)
✅ 01_sample_images.png            (Figure 1)
✅ 03_mobilenet_curves.png         (Figure for paper)
✅ 04_efficientnet_curves.png      (Figure 3)
✅ 07_efficientnet_cm.png          (Figure 4)
✅ 09_model_comparison.png         (Figure 2)
✅ 10_gradcam_visualization.png    (Figure 6)
✅ 11_degradation_chart.png        (Figure 5)
✅ TABLE1_model_comparison.txt     (Table IV numbers)
✅ TABLE2_degradation_results.txt  (Table V numbers)
```

---

## 📝 Paper & Citations

### Paper Information

| Field | Detail |
|---|---|
| **Title** | AI-Generated Image Detection: A Deep Learning Framework for Visual Misinformation Analysis on Social Media |
| **Authors** | Shyam Kishor Sah, Pandit Dhananjay, Nitika K. Yadav, Amit K. Shrivastava |
| **Conference** | INSSC 2026 — Indo–Nepal Social Science Conference |
| **Venue** | ACEM, Kathmandu, Nepal |
| **Date** | December 18–20, 2026 |
| **Format** | IEEE Citation, Single Column, A4 |
| **Length** | ~4,800 words, 5 tables, 6 figures |
| **Keywords** | AI-generated image detection, deep learning, visual misinformation, convolutional neural network, transfer learning, Grad-CAM |

### Paper Structure

```
PAPER STRUCTURE
═══════════════════════════════════════
 Abstract (250 words)
 Keywords (6)
 ├── 1. Introduction
 │   ├── A. Background and Motivation
 │   ├── B. Problem Statement
 │   ├── C. Research Gap
 │   ├── D. Research Questions (RQ1–RQ4)
 │   ├── E. Research Objectives (O1–O4)
 │   ├── F. Contributions (4)
 │   └── G. Organization of the Paper
 ├── 2. Literature Review
 │   ├── A. AI-Generated Images & Misinformation
 │   ├── B. Deep Learning for Image Classification
 │   ├── C. AI-Generated Image Detection Methods
 │   ├── D. Explainability with Grad-CAM
 │   ├── E. Robustness Under Degradation
 │   └── F. Research Gap (TABLE I)
 ├── 3. Research Methodology
 │   ├── A. Research Design
 │   ├── B. Dataset (TABLE II)
 │   ├── C. Preprocessing & Augmentation
 │   ├── D. Model Architectures (TABLE III)
 │   ├── E. Training Configuration
 │   ├── F. Evaluation Metrics (Eq. 1–2)
 │   ├── G. Social Media Degradation Protocol
 │   └── H. Explainability Method
 ├── 4. Results / Findings
 │   ├── A. Sample Dataset Visualisation (Fig. 1)
 │   ├── B. Overall Model Performance (TABLE IV)
 │   ├── C. Model Performance Comparison (Fig. 2)
 │   ├── D. Training Convergence (Fig. 3)
 │   ├── E. Confusion Matrix Analysis (Fig. 4)
 │   ├── F. Social Media Degradation (TABLE V + Fig. 5)
 │   └── G. Explainability Analysis (Fig. 6)
 ├── 5. Discussion
 │   ├── A. Interpretation of Model Performance
 │   ├── B. Comparison with Prior Studies
 │   ├── C. Robustness Findings & Implications
 │   └── D. Grad-CAM Interpretability
 ├── 6. Conclusion
 ├── 7. Implications & Recommendations
 ├── 8. Limitations & Scope for Future Research
 │   ├── A. Limitations (7 points)
 │   └── B. Scope for Future Research (8 directions)
 ├── References [1]–[25] (IEEE format, 8pt TNR)
 └── Acknowledgment
```

### Key References Used

| # | Reference | Relevance |
|---|---|---|
| [1] | Rombach et al. (2022) — Stable Diffusion | Foundation of AI image generation |
| [2] | Vosoughi et al. (2018) — Spread of fake news | Misinformation motivation |
| [8] | Selvaraju et al. (2017) — Grad-CAM | Explainability method used |
| [9] | Bird & Lotfi (2024) — CIFAKE | **Primary dataset** |
| [13] | He et al. (2016) — ResNet | Architecture used |
| [14] | Tan & Le (2019) — EfficientNet | Architecture used |
| [15] | Howard et al. (2019) — MobileNetV3 | Architecture used |
| [19] | Rossler et al. (2019) — FaceForensics++ | Robustness benchmark comparison |
| [21] | Sah et al. (2026) — ICOIICS paper | Authors' prior work (self-citation) |

### How to Cite This Paper

```bibtex
@inproceedings{sah2026aigimage,
  title     = {AI-Generated Image Detection: A Deep Learning Framework
               for Visual Misinformation Analysis on Social Media},
  author    = {Sah, Shyam Kishor and Dhananjay, Pandit and
               Yadav, Nitika K. and Shrivastava, Amit K.},
  booktitle = {Proceedings of the Indo--Nepal Social Science
               Conference (INSSC 2026)},
  year      = {2026},
  address   = {Kathmandu, Nepal},
  month     = {December},
  pages     = {1--8}
}
```

---

## 🏆 Key Findings & Conclusions

### Summary of Results

```
╔═══════════════════════════════════════════════════════════════╗
║                 KEY FINDINGS AT A GLANCE                     ║
╠═══════════════════════════════════════════════════════════════╣
║                                                               ║
║  🥇 EfficientNet-B0: BEST MODEL                              ║
║     ├── Accuracy  : 98.61%  (highest)                        ║
║     ├── F1-Score  : 98.60%  (highest)                        ║
║     ├── Precision : 99.03%  (highest)                        ║
║     ├── Recall    : 98.18%                                   ║
║     └── AUC-ROC   : 99.88%                                   ║
║                                                               ║
║  🥈 MobileNetV3: BEST LIGHTWEIGHT MODEL                      ║
║     ├── Accuracy  : 98.51%  (comparable to EfficientNet)     ║
║     ├── Parameters: ~2.5M   (5× fewer than EfficientNet)     ║
║     └── Best for  : Mobile/edge deployment                   ║
║                                                               ║
║  🌐 SOCIAL MEDIA ROBUSTNESS                                  ║
║     ├── JPEG Compression : ✅ ROBUST (no significant drop)   ║
║     ├── Gaussian Blur    : ✅ ROBUST (< 2% drop)             ║
║     ├── Resize 112px     : ⚠️  MINOR (-1.73%)               ║
║     ├── Resize 64px      : ❌ SEVERE (-23.56%)               ║
║     └── Noise σ=10       : ❌ SEVERE (-35.22%)               ║
║                                                               ║
║  💡 GRAD-CAM FINDING                                         ║
║     Model focuses on texture inconsistencies and             ║
║     boundary artifacts in AI-generated images                ║
╚═══════════════════════════════════════════════════════════════╝
```

### Practical Implications

| Stakeholder | Implication |
|---|---|
| **Platform operators** | Framework works well post-JPEG-compression — safe to deploy on Facebook, WhatsApp |
| **Fact-checkers** | Grad-CAM provides transparent visual evidence to support human verification |
| **Researchers** | Noise and resizing robustness gaps need attention — robustness-aware training required |
| **Policymakers** | AI detection must complement, not replace, media literacy education |

### Limitations & Future Work

```
LIMITATIONS                          FUTURE WORK
════════════                         ═══════════
✗ CIFAKE: 32×32px only          →  Evaluate on GenImage (high-res)
✗ Single generator (SD)         →  Cross-generator generalization
✗ Only 5 training epochs        →  Extended training experiments
✗ No real social media data     →  Collect real-world FB/WA images
✗ Grad-CAM: post-hoc only       →  Inherently interpretable models
✗ No claim verification         →  Combine with text verification
```

---

## 📊 Research Journey Timeline

```
RESEARCH JOURNEY
═════════════════════════════════════════════════════════════

[Step 1] Topic Selection
         └── Deep learning for AI-image detection
             targeting INSSC 2026 (Theme 5 & 7)

[Step 2] Dataset
         └── CIFAKE downloaded from Kaggle
             (120,000 images, 32×32px, CC0 license)

[Step 3] Environment Setup
         └── Python 3.11.9 + PyTorch 2.6.0+cu124
             RTX 3050 (local) + T4 GPU (Colab)

[Step 4] Training Pipeline
         └── 3 models × 5 epochs
             ~90–110 min total training time

[Step 5] Evaluation
         └── 5 metrics on 20,000 test images
             EfficientNet-B0 wins (98.61%)

[Step 6] Degradation Experiments
         └── 10 social media conditions tested
             JPEG robust, noise/resize = threat

[Step 7] Explainability
         └── Grad-CAM on best model
             Texture features confirmed

[Step 8] Paper Writing
         └── IEEE format, 8 sections
             4,800 words, 5 tables, 6 figures
             25 IEEE references

[Step 9] Final Paper
         └── INSSC_2026_Final_Paper_FIXED.docx ✅
```

---

## 📌 Quick Reference

| Item | Value |
|---|---|
| **Best model** | EfficientNet-B0 |
| **Best accuracy** | 98.61% |
| **Dataset** | CIFAKE (120,000 images) |
| **Training time** | ~90–110 min (T4 GPU) |
| **Robustness** | Strong vs JPEG, weak vs noise |
| **Final paper** | `papers/INSSC_2026_Final_Paper_FIXED.docx` |
| **Conference** | INSSC 2026, ACEM Kathmandu |
| **Conference dates** | Dec 18–20, 2026 |
| **Paper format** | IEEE, A4, TNR 12pt, 1.5 spacing, 1-inch margins |
| **Citations** | 25 IEEE-format references |

---

<div align="center">

---

*This research was conducted as a submission to the Indo–Nepal Social Science Conference (INSSC) 2026.*
*All experiments were reproducible with fixed random seed 42.*

**Department of Computer Engineering**
**Nepal College of Information Technology, Lalitpur, Nepal**

---

</div>
