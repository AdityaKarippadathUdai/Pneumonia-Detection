<div align="center">

# 🫁 HYBRID PNEUMONIA DETECTION

### Explainable Chest X-Ray Classification

**Powered by EfficientNet-B0 + Swin Transformer Tiny**


**A hybrid CNN–Transformer research framework for classifying chest X-ray images as NORMAL or PNEUMONIA, with visual explanations using Grad-CAM, SHAP, and LIME.**

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c?logo=pytorch&logoColor=white)
![Architecture](https://img.shields.io/badge/Architecture-EfficientNet--B0%20%2B%20Swin-7c3aed)
![Task](https://img.shields.io/badge/Task-Binary%20Classification-0891b2)
![XAI](https://img.shields.io/badge/XAI-Grad--CAM%20%7C%20SHAP%20%7C%20LIME-16a34a)
![Status](https://img.shields.io/badge/Status-Research%20Project-orange)

[Overview](#-overview) •
[Architecture](#-live-architecture) •
[Explainable AI](#-explainable-ai) •
[Training](#-training-configuration) •
[Setup](#-setup-and-execution)

</div>

---

## 📌 Overview

This project presents a hybrid deep learning framework for pneumonia detection from chest X-ray images. It combines two complementary image-encoding approaches:

- **EfficientNet-B0:** A convolutional neural network (CNN) branch designed to learn local visual patterns, textures, and spatial details.
- **Swin Transformer Tiny:** A hierarchical vision transformer branch designed to learn contextual relationships and attention-based representations.

The feature vectors from both branches are concatenated and passed through a fully connected classification head to produce a binary prediction.

### Classification Classes

| Class | Meaning |
|---|---|
| 🟢 NORMAL | The model assigns the image to the normal class. |
| 🔴 PNEUMONIA | The model assigns the image to the pneumonia class. |

The project also explores Explainable AI (XAI) through Grad-CAM, SHAP, and LIME to help inspect the image regions and features that influence individual model predictions.

> ⚠️ **Research and educational use only.** This project is not a medical device and must not be used as a substitute for clinical assessment, radiologist interpretation, or professional medical advice. A model output is not a confirmed diagnosis.

---

## ✨ Key Features

- 🧠 Hybrid CNN + Vision Transformer architecture.
- 🏗️ EfficientNet-B0 pretrained on ImageNet.
- 🔎 Swin Transformer Tiny pretrained on ImageNet.
- 🔗 Feature concatenation and fully connected classification head.
- 🩻 Binary chest X-ray classification: NORMAL / PNEUMONIA.
- 🧪 Image augmentation using Albumentations.
- ⚡ Automatic Mixed Precision (AMP) training.
- 🎯 AdamW optimizer and cosine annealing learning-rate scheduler.
- 🛑 Early stopping with patience of 5 epochs.
- 💾 Automatic best-model checkpointing.
- 📈 Training-history logging and learning curves.
- 📊 Confusion matrix, ROC curve, and classification report.
- 🧩 Explainability using Grad-CAM, SHAP, and LIME.

---

## 🖥️ Live Architecture

The animated diagram below represents the major stages of the hybrid workflow.

The SVG is a self-contained visual overview; it does not execute the trained model or perform inference inside GitHub.

<p align="center">
  <img src="Assets/pneumonia-detection-live.svg" alt="Animated architecture of the hybrid pneumonia detection model" width="100%">
</p>

### 🔄 End-to-End Workflow

```text
                  🩻 Chest X-ray Image
                           |
                           v
                 🧰 Image Preprocessing
                           |
                           v
                  🧪 Data Augmentation
                           |
              +------------+------------+
              |                         |
              v                         v
       🧠 EfficientNet-B0       🔭 Swin Transformer Tiny
          CNN Branch               Transformer Branch
              |                         |
              v                         v
        1280-D Features           768-D Features
              |                         |
              +------------+------------+
                           |
                           v
                  🔗 Feature Concatenation
                         2048-D
                           |
                           v
                 🧮 Fully Connected Head
                           |
                           v
                  ⚖️ Binary Classification
                     /             \
                    v               v
                 NORMAL         PNEUMONIA
                           |
                           v
                   🧩 XAI Explanations
                 Grad-CAM | SHAP | LIME
```

---

## 🧠 Hybrid Network Design

### 1. CNN Branch — EfficientNet-B0

EfficientNet-B0 is used to learn local image representations, including:

- Local visual patterns and edges.
- Texture variations.
- Spatial details and feature combinations.
- Patterns that may be relevant to lung opacity or infiltrates.

**Feature representation:** 1280 dimensions.

### 2. Transformer Branch — Swin Transformer Tiny

Swin Transformer Tiny provides a complementary representation through:

- Hierarchical visual features.
- Contextual relationships across image regions.
- Window-based self-attention representations.
- Long-range contextual information.

**Feature representation:** 768 dimensions.

### 3. Feature Fusion

The feature vectors from both branches are concatenated.

```text
EfficientNet-B0 output        = 1280 features
Swin Transformer Tiny output  =  768 features
                               ----------------
Fused representation         = 2048 features
```

The resulting 2048-dimensional feature vector is passed to the classification head.

### 4. Classification Head

The described classification head follows this sequence:

```text
Fused 2048-dimensional feature vector
                 |
                 v
               Linear
                 |
                 v
             BatchNorm
                 |
                 v
                ReLU
                 |
                 v
              Dropout
                 |
                 v
               Linear
                 |
                 v
             BatchNorm
                 |
                 v
                ReLU
                 |
                 v
              Dropout
                 |
                 v
            Output Layer
                 |
                 v
         NORMAL / PNEUMONIA
```

---

## 🗂️ Dataset

**Dataset:** Chest X-Ray Images (Pneumonia) by Paul Mooney.

🔗 [Open the dataset on Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

The dataset contains pediatric chest X-ray images organized into two categories:

- NORMAL
- PNEUMONIA

### 📁 Expected Dataset Structure

```text
chest_xray/
│
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
│
├── val/
│   ├── NORMAL/
│   └── PNEUMONIA/
│
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

The training, validation, and test folders are maintained as separate dataset splits.

Use the test split for final evaluation rather than model selection.

---

## 🧪 Image Preprocessing and Augmentation

The model uses an input image size of **224 × 224**.

The described preprocessing and augmentation operations include:

| Operation | Purpose |
|---|---|
| Resize | Standardizes image dimensions. |
| Horizontal Flip | Introduces horizontal variation during training. |
| Rotation | Adds orientation variation. |
| Shift and Scale | Varies image positioning and scale. |
| Random Brightness | Varies image intensity. |
| Random Contrast | Varies image contrast. |
| Gaussian Blur | Introduces mild blur variation. |
| Normalization | Scales image values for model input. |

**Augmentation Library:** Albumentations.

> Augmentation should be applied to training data only. Validation and test preprocessing should remain consistent and should not introduce random training-time transformations.

---

## ⚙️ Training Configuration

The following configuration reflects the project details supplied for this README.

| Parameter | Configuration |
|---|---|
| Input Image Size | 224 × 224 |
| Batch Size | 32 |
| Epochs | 25 |
| Optimizer | AdamW |
| Learning Rate | 1e-4 |
| Weight Decay | 1e-4 |
| Loss Function | BCEWithLogitsLoss |
| LR Scheduler | CosineAnnealingLR |
| Mixed Precision | Enabled (AMP) |
| Early Stopping Patience | 5 |
| Pretrained Weights | ImageNet |

### 🚀 Training Techniques

- **AdamW:** Optimizer used for parameter updates with decoupled weight decay.
- **CosineAnnealingLR:** Learning-rate scheduling over training.
- **Automatic Mixed Precision:** Enables mixed-precision operations where supported.
- **Early Stopping:** Configured with a patience of five epochs.
- **Best Checkpoint:** Saves the best-performing model checkpoint according to the notebook's selection criterion.
- **Training History:** Records training and validation progress.

---

## 📊 Evaluation

The project evaluates the classifier using the following metrics:

| Metric | Description |
|---|---|
| Accuracy | Overall fraction of correct predictions. |
| Precision | Fraction of positive predictions that are correct. |
| Recall | Fraction of actual positive cases identified. |
| F1-Score | Harmonic mean of precision and recall. |
| ROC-AUC | Measures discrimination across classification thresholds. |
| Confusion Matrix | Displays correct and incorrect predictions by class. |
| Classification Report | Provides per-class precision, recall, and F1-score. |

### 📈 Training and Evaluation Plots

The training workflow can generate:

- Training loss.
- Validation loss.
- Training accuracy.
- Validation accuracy.
- Learning-rate curve.
- Accuracy curve.
- Loss curve.
- Confusion matrix.
- ROC curve.

> 📌 **Results Reporting:** Add actual measured scores and plots from your completed evaluation run here. No accuracy, precision, recall, F1-score, or ROC-AUC values are stated because no numerical results were provided in the project description. Do not insert estimated or fabricated metrics.

---

## 🧩 Explainable AI

The project includes three complementary explanation methods.

These visualizations are intended to support model inspection; they do not prove that the model is reasoning clinically correctly.

### 🔥 Grad-CAM

Gradient-weighted Class Activation Mapping (Grad-CAM) creates a heatmap indicating image regions associated with a CNN prediction.

**Expected Project Output:**

```text
gradcam_result.png
```

**Purpose:**

Inspect a heatmap overlay on the chest X-ray to see which regions contributed to the CNN branch's activation for a selected class.

### 🧬 SHAP

SHapley Additive exPlanations (SHAP) attributes a model output to input features.

**Expected Project Output:**

```text
shap_explanation.png
```

**Purpose:**

Inspect feature or image-region attributions to understand which parts of an input contribute toward a prediction.

### 🧪 LIME

Local Interpretable Model-agnostic Explanations (LIME) explains an individual prediction by perturbing interpretable parts of the input.

**Expected Project Output:**

```text
lime_explanation.png
```

**Purpose:**

Inspect superpixel-based local explanations for an individual chest X-ray.

### 🖼️ Explanation Gallery

When the generated images are committed to the repository, they can be displayed here.

| Grad-CAM | SHAP | LIME |
|---|---|---|
| ![Grad-CAM](outputs/gradcam_result.png) | ![SHAP](outputs/shap_explanation.png) | ![LIME](outputs/lime_explanation.png) |

> If your repository stores these images under different paths or filenames, update the links above to match the actual files.

---

## 💾 Saved Models and Artifacts

The project description identifies the following model and output files:

| File | Description |
|---|---|
| `best_hybrid_model.pth` | Best model checkpoint. |
| `hybrid_effnet_swin_final.pth` | Final model checkpoint. |
| `training_history.csv` | Training history. |
| `gradcam_result.png` | Grad-CAM visualization. |
| `shap_explanation.png` | SHAP explanation. |
| `lime_explanation.png` | LIME explanation. |

### 📊 Training and Evaluation Outputs

Additional training and evaluation plots may include:

```text
accuracy.png
loss.png
confusion_matrix.png
roc_curve.png
```

---

## 🧱 Project Structure

The following is the logical project layout described for this project.

```text
Hybrid-Pneumonia-Detection/
│
├── Assets/
│   └── pneumonia-detection-live.svg
│
├── notebooks/
│   └── Hybrid_Pneumonia.ipynb
│
├── models/
│   ├── best_hybrid_model.pth
│   └── hybrid_effnet_swin_final.pth
│
├── outputs/
│   ├── accuracy.png
│   ├── loss.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── gradcam_result.png
│   ├── shap_explanation.png
│   └── lime_explanation.png
│
├── dataset/
│
├── requirements.txt
├── README.md
└── LICENSE
```

> Adjust the paths if the checked-in repository uses a different structure.

---

## 🛠️ Tech Stack

| Area | Tools / Libraries |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch, TorchVision |
| Model Ecosystem | TIMM |
| Image Augmentation | Albumentations |
| Numerical Computing | NumPy |
| Data Handling | Pandas |
| Visualization | Matplotlib |
| Image Processing | OpenCV |
| Evaluation | Scikit-learn |
| CNN Explanation | Grad-CAM |
| Feature Attribution | SHAP |
| Local Explanation | LIME |
| Progress Display | TQDM |

---

## 💻 Setup and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/AdityaKarippadathUdai/Pneumonia-Detection.git
```

### 2. Open the Project Directory

```bash
cd Pneumonia-Detection
```

### 3. Create and Activate a Virtual Environment

Creating a virtual environment is recommended.

**Windows:**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux:**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

Use a PyTorch installation compatible with your Python version and hardware.

If the requirements file does not pin a compatible PyTorch build, follow the official [PyTorch installation guide](https://pytorch.org/get-started/locally/).

### 5. Prepare the Dataset

Download the [Chest X-Ray Images (Pneumonia) dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) and arrange it according to the dataset structure described above.

Update notebook paths if your local dataset directory differs.

### 6. Run the Notebook

Open the following notebook:

```text
notebooks/Hybrid_Pneumonia.ipynb
```

Run the notebook cells in sequence.

The described workflow covers:

1. Dataset loading.
2. Image preprocessing and augmentation.
3. Hybrid model creation.
4. Model training.
5. Validation and evaluation.
6. Explainability analysis.
7. Model and output saving.

> ⚠️ Exact notebook cell order, command-line entry points, and inference interfaces should be checked against the current repository implementation.

---

## 📦 Main Dependencies

The project description lists the following main libraries:

- Python
- PyTorch
- TorchVision
- TIMM
- Albumentations
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- OpenCV
- Grad-CAM
- SHAP
- LIME
- TQDM

The `requirements.txt` file should remain the source of truth for installable package names and compatible versions.

---

## 🔮 Future Improvements

Potential extensions identified for the project include:

- 🩺 Multi-class chest disease classification.
- 🫁 Lung segmentation before classification.
- 🧠 Self-supervised pretraining.
- 🎓 Knowledge distillation.
- 🔗 Ensemble learning.
- 📱 Mobile deployment.
- ⚡ Quantization for edge deployment.
- 🚀 TensorRT optimization.
- 📦 ONNX export.
- 🌐 Web application deployment.

---

## 🙏 Acknowledgements

- **Dataset:** Paul Mooney — Chest X-Ray Images (Pneumonia) on Kaggle.
- **Pretrained Model Families:** EfficientNet and Swin Transformer.
- **Deep Learning Framework:** PyTorch.
- **Model Ecosystem:** TIMM.
- **Image Augmentation:** Albumentations.
- **Explainability Tools:** Grad-CAM, SHAP, and LIME.

Please review the licenses and usage terms for the dataset, pretrained weights, and third-party libraries before redistribution or commercial use.

---

## 📚 Citation

If you use or refer to this project in academic work, the following project title can be used as a descriptive citation:

**Hybrid EfficientNet-B0 and Swin Transformer for Explainable Pneumonia Detection from Chest X-Ray Images using Deep Learning and Explainable AI.**

Add formal author, institution, publication, and year details if a citable paper or report becomes available.

---

## ⚖️ License and Disclaimer

This project is intended for academic and research purposes.

Refer to the repository's `LICENSE`, dataset terms, and licenses of all pretrained models and dependencies before reuse.

### Medical Disclaimer

The classifier is an experimental research system. Its outputs may be incorrect, biased, or unreliable outside the data and evaluation conditions used during development.

It is not intended for diagnosis, screening, triage, or treatment decisions.

Clinical decisions must be made by qualified healthcare professionals using appropriate medical evidence.

---

<div align="center">

### 🫁 Hybrid Learning · 🔍 Explainable AI · 📊 Responsible Evaluation

**Built for learning, experimentation, and research in medical image analysis.**

⭐ If you find this project useful, consider starring the repository.

</div>

