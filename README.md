# 😃 Facial Emotion Recognition

**A from-scratch CNN in PyTorch that classifies facial expressions into five emotions, with a leakage-free 70/15/15 protocol, a v1 → v2 model comparison, Grad-CAM explainability and a live webcam demo.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CNN-EE4C2C?logo=pytorch&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-Demo-F97316)
![Colab](https://img.shields.io/badge/Colab-T4-F9AB00?logo=googlecolab&logoColor=white)

---

## Overview

| | |
|---|---|
| **Task** | Multi-class facial expression classification |
| **Classes** | Angry · Fear · Happy · Sad · Surprise |
| **Dataset** | [Human Face Emotions](https://www.kaggle.com/datasets/samithsachidanandan/human-face-emotions) (Kaggle), ~59K images |
| **Split** | Stratified **70 / 15 / 15** train / validation / test (seed 42, saved to `splits.json`) |
| **Input** | RGB, resized to 128×128 |
| **Primary metric** | **Macro-F1** on the test split (plus accuracy and per-class F1) |

## Results (test split, evaluated once)

| Model | Params | Best epoch | Test accuracy | Test macro-F1 |
|---|---|---|---|---|
| v1: original CNN, original recipe | 3,305,285 | [X] | [X] | [X] |
| v2: BN + GAP CNN, improved recipe | 1,174,501 | [X] | [X] | [X] |

> Fill these from `outputs/results.json` after running `train.py` on a Colab T4.

## Models

**v1: EmotionNet** (original, unchanged)
```
Conv 3×3 (32) → ReLU → MaxPool → Conv (64) → ReLU → MaxPool → Conv (128) → ReLU → MaxPool
→ Flatten (128×14×14) → FC 128 → Dropout 0.5 → FC 5
```

**v2: EmotionNetV2**
```
4 × [ Conv3×3-BN-ReLU → Conv3×3-BN-ReLU → MaxPool ]   widths 32 → 64 → 128 → 256
→ Global Average Pooling → Dropout 0.3 → FC 5
```
BatchNorm stabilises training; Global Average Pooling replaces the 3.2M-parameter flatten layer (v2 has 64% fewer parameters), which reduces overfitting and gives cleaner Grad-CAM maps.

## Training recipes

| | v1 | v2 |
|---|---|---|
| Optimiser | Adam, lr 1e-3 | AdamW + OneCycle (max_lr 3e-3, wd 5e-4) |
| Loss | Cross-entropy | Class-weighted cross-entropy (weights from train split) |
| Augmentation | none | RandomResizedCrop, flip, ±10° rotation, colour jitter, grayscale, random erasing |
| Model selection | val loss, patience 5 | val macro-F1, patience 7 |
| Precision | AMP on GPU | AMP on GPU |

## Bug fixes in this version

1. **Early stopping kept the wrong weights.** `model.state_dict().copy()` is a shallow copy whose tensors alias the live parameters, so the "best" weights silently became the latest weights. Now `copy.deepcopy(model.state_dict())` (see `tests/test_early_stopping.py`).
2. **Best weights were restored only if early stopping fired.** Now always restored after training.
3. **No held-out test set.** The validation split was used both to stop training and to report the final score, which is optimistic. Now 70/15/15, with the test split used once.
4. **Augmentation-safe splitting.** Splits are index-based with separate train/eval transforms, so augmentation never reaches validation or test images.
5. `num_workers=4` on Colab's 2-core runtime raised a warning; now 2.

## Quick start

**Colab (T4):** open `notebooks/Face_Emotion_Recognition_v2_Colab.ipynb` and run all. It downloads the data with `kagglehub`, trains v1 and v2, and writes everything to `outputs/`.

**Local:**
```bash
pip install -r requirements.txt
python tests/test_early_stopping.py
python train.py --data_dir /path/to/Data          # both models
python app.py --checkpoint outputs/best_v2.pth    # demo
```

## Project structure
```
├── notebooks/
│   ├── Face_Emotion_Recognition.ipynb          # original v1 notebook (kept for reference)
│   └── Face_Emotion_Recognition_v2_Colab.ipynb # v1 vs v2 experiment on Colab T4
├── src/
│   ├── model.py     # EmotionNet (v1), EmotionNetV2, loader
│   ├── data.py      # stratified 70/15/15 split, transforms, class weights
│   ├── engine.py    # training loop, deepcopy early stopping, evaluation
│   └── gradcam.py   # Grad-CAM for either model
├── tests/test_early_stopping.py
├── train.py         # full experiment → outputs/
├── app.py           # Gradio web/webcam demo
└── requirements.txt
```

## Author
**Nader Alshehri**, AI Engineer (ML, LLMs & AI Agents) · [LinkedIn](https://www.linkedin.com/in/nader-alshehri-15671b298)
