
# Hybrid EfficientNet-B0 + Swin Transformer for Pneumonia Detection from Chest X-Ray Images

## Overview

This project presents a **hybrid deep learning framework** for automatic pneumonia detection using chest X-ray images. The proposed architecture combines the strengths of a **Convolutional Neural Network (EfficientNet-B0)** and a **Vision Transformer (Swin Transformer Tiny)** to improve feature extraction and classification performance.

The CNN branch specializes in learning local visual patterns such as lung opacities, infiltrates, and texture variations, while the Swin Transformer captures long-range contextual dependencies through hierarchical self-attention. By fusing features extracted from both models, the hybrid architecture achieves more robust and accurate pneumonia classification.

In addition to classification, the project incorporates multiple Explainable AI (XAI) techniques, including **Grad-CAM**, **SHAP**, and **LIME**, to provide interpretable visual explanations of model predictions.

---

# Features

- Hybrid CNN + Transformer architecture
- EfficientNet-B0 pretrained on ImageNet
- Swin Transformer Tiny pretrained on ImageNet
- Binary classification:
  - Normal
  - Pneumonia
- Data augmentation using Albumentations
- Mixed Precision (AMP) training
- AdamW optimizer
- Cosine Annealing Learning Rate Scheduler
- Early Stopping
- Automatic Best Model Checkpoint
- Training History Logging
- Confusion Matrix
- ROC Curve
- Classification Report
- Explainable AI:
  - Grad-CAM
  - SHAP
  - LIME

---

# Dataset

Dataset:

**Chest X-Ray Images (Pneumonia)**

https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

The dataset contains pediatric chest X-ray images categorized into two classes.

```

NORMAL
PNEUMONIA

```

Directory Structure

```

chest_xray/

│

├── train/
│     ├── NORMAL/
│     └── PNEUMONIA/
│
├── val/
│     ├── NORMAL/
│     └── PNEUMONIA/
│
└── test/
├── NORMAL/
└── PNEUMONIA/

```

---

# Project Architecture

```

```
               Chest X-Ray Image
                       │
                       ▼
            Image Preprocessing
                       │
                       ▼
              Data Augmentation
                       │
      ┌────────────────┴────────────────┐
      │                                 │
      ▼                                 ▼
```

EfficientNet-B0                 Swin Transformer Tiny
(CNN Branch)                   (Transformer Branch)
│                                 │
▼                                 ▼
Feature Vector                  Feature Vector
│                                 │
└──────────────┬──────────────────┘
▼
Feature Concatenation
▼
Fully Connected Layers
▼
Binary Classification
▼
Normal                Pneumonia

```

---

# Hybrid Network

## CNN Branch

EfficientNet-B0 is responsible for:

- Learning local features
- Edge detection
- Texture representation
- Lesion extraction
- Lung opacity localization

Output Feature Size

```

1280

```

---

## Transformer Branch

Swin Transformer Tiny learns

- Global relationships
- Hierarchical representations
- Long-range contextual information
- Self-attention features

Output Feature Size

```

768

```

---

## Feature Fusion

The extracted features are concatenated.

```

1280 + 768 = 2048 Features

```

The fused representation is passed through

```

Linear
↓

BatchNorm

↓

ReLU

↓

Dropout

↓

Linear

↓

BatchNorm

↓

ReLU

↓

Dropout

↓

Output Layer

```

---

# Data Augmentation

Training images undergo

- Resize
- Horizontal Flip
- Rotation
- Shift
- Scale
- Random Brightness
- Random Contrast
- Gaussian Blur
- Normalization

Libraries Used

```

Albumentations

```

---

# Training Configuration

Image Size

```

224 × 224

```

Batch Size

```

32

```

Optimizer

```

AdamW

```

Learning Rate

```

1e-4

```

Weight Decay

```

1e-4

```

Loss Function

```

BCEWithLogitsLoss

```

Learning Rate Scheduler

```

CosineAnnealingLR

```

Mixed Precision

```

Enabled

```

Early Stopping

```

Patience = 5

```

Epochs

```

25

```

---

# Evaluation Metrics

The model is evaluated using

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- Confusion Matrix
- Classification Report

---

# Explainable AI

## Grad-CAM

Grad-CAM visualizes the important lung regions influencing the CNN branch's prediction.

Outputs

- Heatmap
- Overlay on Chest X-Ray

---

## SHAP

SHAP explains how different image regions contribute positively or negatively toward the final prediction.

Outputs

- Feature Attribution
- Pixel Importance

---

## LIME

LIME explains individual predictions using superpixel perturbations.

Outputs

- Local Explanation
- Superpixel Visualization

---

# Training Outputs

During training the following are generated

```

Training Loss

Validation Loss

Training Accuracy

Validation Accuracy

Learning Rate

```

Plots include

- Accuracy Curve
- Loss Curve
- Learning Rate Curve

---

# Saved Models

Best Model

```

best_hybrid_model.pth

```

Final Model

```

hybrid_effnet_swin_final.pth

```

Training History

```

training_history.csv

```

Grad-CAM Output

```

gradcam_result.png

```

LIME Output

```

lime_explanation.png

```

SHAP Output

```

shap_explanation.png

```

---

# Project Directory

```

Hybrid-Pneumonia-Detection/

│

├── notebooks/
│     └── Hybrid_Pneumonia.ipynb
│
├── models/
│     ├── best_hybrid_model.pth
│     └── hybrid_effnet_swin_final.pth
│
├── outputs/
│     ├── accuracy.png
│     ├── loss.png
│     ├── confusion_matrix.png
│     ├── roc_curve.png
│     ├── gradcam_result.png
│     ├── shap_explanation.png
│     └── lime_explanation.png
│
├── dataset/
│
├── requirements.txt
│
├── README.md
│
└── LICENSE

````

---

# Installation

Clone the repository

```bash
git clone <repository-url>
````

Move into the project directory

```bash
cd Hybrid-Pneumonia-Detection
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# Running the Notebook

Open the notebook

```
Hybrid_Pneumonia.ipynb
```

Run all cells sequentially.

The notebook performs

1. Data Loading
2. Data Augmentation
3. Model Creation
4. Training
5. Evaluation
6. Explainability
7. Model Saving

---

# Requirements

Main Libraries

```
Python

PyTorch

TorchVision

TIMM

Albumentations

NumPy

Pandas

Matplotlib

Scikit-Learn

OpenCV

Grad-CAM

SHAP

LIME

TQDM
```

---

# Future Improvements

* Multi-class chest disease classification
* Chest X-ray segmentation before classification
* Self-supervised pretraining
* Knowledge Distillation
* Ensemble learning
* Quantization for edge deployment
* TensorRT optimization
* ONNX export
* Web application deployment
* Mobile deployment

---

# Acknowledgements

Dataset

Paul Mooney

Chest X-Ray Images (Pneumonia)

https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

Pretrained Models

* EfficientNet
* Swin Transformer

Frameworks

* PyTorch
* TIMM
* Albumentations
* SHAP
* LIME
* Grad-CAM

---

# License

This project is intended for academic and research purposes.

Please refer to the original dataset license and the licenses of the pretrained models before using this project for commercial applications.

---

# Citation

If you use this project in your research, please cite:

```
Hybrid EfficientNet-B0 and Swin Transformer for Explainable Pneumonia Detection from Chest X-Ray Images using Deep Learning and Explainable AI.
```



