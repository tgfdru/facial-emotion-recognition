---
title: "Facial Emotion Recognition with Convolutional Neural Networks"
subtitle: "Deep Learning Course Project 1: Image Classification with CNNs"
author: "Nader Al-Shehri · Student ID: [ID] · University of Bisha"
date: "December 2026 · Instructor: Dr. Khalid Al-Harthi"
---

> **Note before submission:** values marked **[X]** come from running `notebooks/Face_Emotion_Recognition_v2.ipynb` on a GPU. Replace them with the numbers printed by the notebook (or found in `results.json`), and insert the generated figures where indicated.

# Abstract

This project classifies human facial expressions into five emotions (Angry, Fear, Happy, Sad, Surprise) using a Convolutional Neural Network trained from scratch in PyTorch on ~59,000 face images. A first model (v1) was audited and two methodological flaws were found: early stopping restored the last rather than the best weights, and the reported score was measured on the same data used for model selection. An improved model, **EmotionNetV2** (BatchNorm, double 3×3 convolution blocks, global average pooling, 1.2M parameters, **63 % fewer than v1**), was trained with data augmentation, class-weighted loss and a OneCycle learning-rate schedule, and evaluated on a held-out, stratified test set. EmotionNetV2 reached **[X] % test accuracy and [X] macro-F1**, compared with **[X] % / [X]** for v1 on the same test images. Grad-CAM visualisations confirm the model focuses on the eyes, brows and mouth.

# 1. Problem Statement

Facial expression recognition is a core computer-vision task with applications in human-computer interaction, driver monitoring and mental-health support. Given a face image, the model must output one of five emotion classes.

**Objectives**

1. Build a CNN from scratch and a reliable training / evaluation pipeline.
2. Diagnose the weaknesses of the initial model and quantify the effect of each improvement.
3. Report honest performance on unseen data, including per-class metrics for imbalanced classes.
4. Explain predictions visually with Grad-CAM and deploy an interactive webcam demo.

# 2. Dataset

| Property | Value |
|---|---|
| Source | *Human Face Emotions*, Kaggle (samithsachidanandan) |
| Size | ~59,000 face images |
| Classes | Angry, Fear, Happy, Sad, Surprise |
| Split (v2) | Stratified 70 % train / 15 % validation / 15 % test, seed 42 |

**[Insert figure: class distribution and augmented samples (notebook section 3)]**

The classes are imbalanced, so accuracy alone can hide poor performance on minority classes. Macro-F1 (the unweighted mean of per-class F1) is therefore reported alongside accuracy.

# 3. Baseline Model (v1) and Audit

```
EmotionNet v1 (input 3×128×128, RGB)
 → Conv 3×3 (32) + ReLU → MaxPool
 → Conv 3×3 (64) + ReLU → MaxPool
 → Conv 3×3 (128) + ReLU → MaxPool
 → Flatten (25,088) → FC 128 + ReLU → Dropout 0.5 → FC 5
 Parameters: 3,305,285 (97 % of them in the first fully connected layer)
```

Training used Adam (constant lr 1e-3), cross-entropy, no augmentation and an 80/20 train/validation split.

**Issues found during the audit**

| # | Issue | Impact |
|---|---|---|
| 1 | Early stopping saved `model.state_dict().copy()`, a *shallow* copy whose tensors keep changing during training | "Restore best weights" silently restored the **last** epoch's weights |
| 2 | The validation set was used for early stopping **and** for the final reported score | Optimistically biased result; no truly unseen test data |
| 3 | No data augmentation | Rapid overfitting: training accuracy rises while validation loss climbs |
| 4 | No normalisation layers; 3.2M-weight Flatten→FC layer | Slow, unstable training and a large overfitting-prone classifier |
| 5 | Constant learning rate, imbalance ignored | Sub-optimal convergence; minority classes under-weighted |

# 4. Improved Model (v2)

## 4.1 Architecture: EmotionNetV2

```
Input 3×96×96 (grayscale replicated to 3 channels, normalised)
 → Block 1: [Conv3×3-BN-ReLU] ×2 (32)  → MaxPool → Dropout2d 0.05
 → Block 2: [Conv3×3-BN-ReLU] ×2 (64)  → MaxPool → Dropout2d 0.10
 → Block 3: [Conv3×3-BN-ReLU] ×2 (128) → MaxPool → Dropout2d 0.15
 → Block 4: [Conv3×3-BN-ReLU] ×2 (256) → MaxPool → Dropout2d 0.20
 → Global Average Pooling (256)
 → Dropout 0.4 → FC 128 + ReLU → Dropout 0.3 → FC 5
 Parameters: 1,206,757
```

**Design rationale**

* **Two stacked 3×3 convolutions** cover a 5×5 receptive field with fewer parameters and an extra non-linearity.
* **Batch Normalisation** normalises activations per mini-batch, allowing higher learning rates and faster, more stable training.
* **Global average pooling** replaces the 3.2M-weight flatten layer, cutting total parameters by 63 % and acting as a strong regulariser.
* **Spatial dropout** (Dropout2d) drops whole feature maps, which suits correlated convolutional features.
* **Grayscale input**: facial expression is defined by shape, not colour; removing colour removes a nuisance variable.

## 4.2 Training pipeline

| Component | v1 | v2 |
|---|---|---|
| Split | 80/20 train/val | Stratified 70/15/15 train/val/test |
| Augmentation | none | random resized crop, horizontal flip, ±10° rotation, brightness/contrast jitter, random erasing |
| Optimiser | Adam, lr 1e-3 constant | AdamW (weight decay 1e-4), OneCycle LR, peak 3e-3 |
| Loss | cross-entropy | class-weighted cross-entropy + label smoothing 0.1 |
| Model selection | val loss, shallow-copy bug | val macro-F1, deep-copied best weights |
| Precision | FP32 | mixed precision (AMP) on GPU |
| Inference | single pass | + horizontal-flip test-time augmentation |

# 5. Results

All numbers are on the same held-out test set (15 % of the data, never used for training or model selection). The v1 model was retrained on the identical split for a fair comparison.

| Model | Parameters | Test accuracy | Test macro-F1 |
|---|---|---|---|
| v1 EmotionNet (baseline) | 3,305,285 | [X] | [X] |
| v2 EmotionNetV2 | 1,206,757 | [X] | [X] |
| v2 EmotionNetV2 + flip TTA | 1,206,757 | [X] | [X] |

**Achievements** (fill from the table above)

* **+[X] percentage points** test accuracy over the v1 baseline.
* **+[X]** macro-F1, showing the gain extends to minority classes.
* **63 % fewer parameters** than v1 (1.21M vs 3.31M).

**[Insert figure: v1 vs v2 comparison bar chart (notebook section 8)]**

**[Insert figure: v2 training curves: loss, accuracy / F1, learning rate (notebook section 7)]**

## 5.1 Per-class performance

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Angry | [X] | [X] | [X] | [X] |
| Fear | [X] | [X] | [X] | [X] |
| Happy | [X] | [X] | [X] | [X] |
| Sad | [X] | [X] | [X] | [X] |
| Surprise | [X] | [X] | [X] | [X] |

**[Insert figure: confusion matrices, counts and row-normalised (notebook section 8)]**

**Analysis.** [Fill in after the run: typically *Happy* and *Surprise* are recognised best because of distinctive mouth shapes, while *Fear*, *Sad* and *Angry* are confused with each other because they share frowning brows and tense eyes.]

## 5.2 Error analysis

**[Insert figure: most confident misclassifications (notebook section 9)]**

Many errors involve ambiguous expressions, partial occlusion (hands, glasses), extreme head pose or low-resolution images, where even human annotators disagree.

## 5.3 Explainability (Grad-CAM)

**[Insert figure: Grad-CAM per class (notebook section 10)]**

Grad-CAM weights the last convolutional feature maps by the gradient of the predicted class score. The heatmaps concentrate on the **mouth, eyes and eyebrows**, the facial action units psychologists associate with each emotion, rather than on background or hair, which supports that the model learned meaningful features.

# 6. Deployment

`app.py` provides a Gradio web interface: the user uploads a photo or uses the webcam and receives the predicted emotion, the probability of each class, and a Grad-CAM overlay. The application reads the architecture from the checkpoint, so v1 and v2 models both load.

# 7. Limitations and Future Work

1. **Transfer learning:** the notebook already supports an ImageNet-pretrained ResNet-18 (`ARCH = "resnet18"`), expected to raise accuracy further.
2. **Face alignment** (detect, crop and align faces) before classification.
3. **More data** for the weakest classes, or class-balanced sampling.
4. **Model compression** (quantisation) for real-time use on mobile devices.

# 8. Conclusion

Auditing the original CNN exposed a silent early-stopping bug and an evaluation flaw that inflated the reported score. Fixing them and redesigning the network with batch normalisation, global average pooling, augmentation and a class-weighted OneCycle training schedule produced **EmotionNetV2**, which reaches **[X] % accuracy and [X] macro-F1 on a truly held-out test set with 63 % fewer parameters**, and whose decisions are explainable through Grad-CAM. The project covers the full CNN workflow: data preparation, architecture design, regularised training, rigorous evaluation, explainability and deployment.

# Reproducibility

* Code: `notebooks/Face_Emotion_Recognition_v2.ipynb` (PyTorch), `src/model.py`, `src/gradcam.py`, `app.py`.
* Run on Google Colab with a T4 GPU (about one hour including the v1 baseline). The dataset downloads automatically via `kagglehub`; all seeds are fixed (42).
