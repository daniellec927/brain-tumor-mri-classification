# Brain Tumor MRI Classification

Test accuracy: 95.4% (glioma recall 89%)

A convolutional neural network (CNN) built in **PyTorch** that classifies brain MRI
scans into four categories: **glioma**, **meningioma**, **pituitary tumor**, or
**no tumor**.

## Dataset

[Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
— 7,023 grayscale MRI images (5,712 train / 1,311 test) across the four classes.
The notebook downloads the data automatically via `gdown`, so no manual setup is required.

## Pipeline

- **Preprocessing** — crops each scan around the brain region and resizes to 150×150.
- **Splits** — train / validation / test splits with the training set augmented
  (flips, rotations) and z-score normalization applied using training-set statistics.
- **Data loading** — images are wrapped in PyTorch `TensorDataset` / `DataLoader` objects.
- **Model** — a custom CNN architecture for 4-class classification.
- **Training** — Adam optimizer with a training loop that tracks loss and accuracy,
  plus loss/accuracy curves.
- **Evaluation** — final test-set accuracy, a confusion matrix, and a per-class
  classification report.

## Tech stack

Python · PyTorch · torchvision · OpenCV · scikit-learn · NumPy · matplotlib

## Getting started

```bash
pip install -r requirements.txt
jupyter notebook brain_tumor_mri_classification.ipynb
```

A GPU is recommended for training (the notebook was developed on a CUDA T4).
