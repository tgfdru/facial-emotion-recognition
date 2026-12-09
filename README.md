# Facial Emotion Recognition with a CNN (Deep Learning Course Project, Part A)

A convolutional neural network written in PyTorch and trained from scratch. It classifies a face photo as one of five emotions: Angry, Fear, Happy, Sad or Surprise.

**Live demo:** [Hugging Face Space](https://huggingface.co/spaces/tgfdru/dl-course-project-cnn-lstm), where you can upload a face photo or use a webcam.

**Notebook:** [`PartA_CNN.ipynb`](PartA_CNN.ipynb). It runs from top to bottom with all outputs saved, using seed 42.

**Team:** Nader Al-Shehri, Ali Sultan Mohammed Al-Harthi, Adel Saleh Al-Khathami. **Course:** Deep Learning, Dr. Khalid Al-Harthi.

## Results (test split, evaluated once)

| Metric | Value |
|---|---|
| Test accuracy | 72.7% (chance level is 20%) |
| Macro-F1 | 0.698 |
| Best class | Happy (F1 0.895) |
| Hardest class | Fear (F1 0.511), mostly confused with Sad |

## Pipeline

1. **Data:** the [Human Face Emotions](https://www.kaggle.com/datasets/samithsachidanandan/human-face-emotions) dataset on Kaggle, 59,099 files. The notebook downloads it with `kagglehub`; the images are not stored in this repository.
2. **Duplicate removal:** the dataset stores many photos more than once, at different sizes or in different colour modes. Each photo gets a fingerprint, and only one copy per fingerprint is kept, leaving 28,813 unique photos.
   - Without this step, 71% of test photos had an identical copy in the training set, and test accuracy was inflated to 87.6%.
3. **Preparation:** photos are converted to RGB and resized to 48×48. The split is stratified 70/15/15, and normalisation uses statistics from the training split only.
4. **Model:** the baseline has three blocks of Conv 3×3 → ReLU → MaxPool (32, 64 and 128 filters), then Flatten → FC 256 → Dropout → FC 5 (1,274,437 parameters). The final model (E6) is a deeper CNN of our own design: four blocks, each Conv → BatchNorm → ReLU twice, then MaxPool and Dropout2d (32, 64, 128 and 256 filters), then FC 256 → BatchNorm → ReLU → Dropout 0.5 → FC 5 (1,765,093 parameters).
5. **Tuning:** a baseline plus five experiments: four change one setting at a time (dropout, learning rate, augmentation, filter count) and one combines the changes that helped. The best model is chosen on validation accuracy, using early stopping and a deep copy of the best weights. Among E1–E5, training-only augmentation helped most (validation accuracy 0.662; the train/validation gap fell from 0.084 to 0.016). E6 adds the deeper design with stronger augmentation (flip, rotation, zoom, shift), AdamW with a one-cycle schedule, label smoothing and test-time augmentation, and reached validation accuracy 0.730, so it is the final model.
6. **Test:** the test split is evaluated once. The notebook reports per-class precision and recall, a confusion matrix, and misclassified photos with an error analysis.
7. **Predict:** `predict_photo(path)` returns the predicted class and its probability.

## Run

Open `PartA_CNN.ipynb` in Jupyter or Colab and run all cells. A GPU is optional; the saved outputs come from a CPU run.

## Other files

`space/` holds the source and model weights of the live demo. `src/`, `train.py`, `app.py` and `tests/` hold an earlier script-based pipeline and a Gradio webcam demo. They are not used for the results above. `tests/test_early_stopping.py` shows why the best weights must be saved with `copy.deepcopy`.
