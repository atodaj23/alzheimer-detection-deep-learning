# Requirements

This document defines the functional and non-functional requirements for the Alzheimer MRI classification system.

---

## Functional Requirements

- The system shall load MRI images from a structured dataset.
- The system shall preprocess images by resizing them to 224×224 pixels.
- The system shall convert images into tensor format suitable for CNN input.
- The system shall normalize image pixel values for stable training.
- The system shall support batch loading of images using DataLoader.
- The system shall train a convolutional neural network on MRI images.
- The system shall classify MRI scans into one of the following classes (in order to detect early AD):
  - Non Demented
  - Very Mild Demented
  - Mild Demented
  - Moderate Demented
- The system shall evaluate model performance using accuracy.
- The system shall generate visual explanations using Grad-CAM.
- The system shall display heatmaps highlighting important brain regions.
- The system shall provide a simple user interface for inference demonstration.
- The system shall allow users to upload MRI images and receive predictions.
---

## Non-Functional Requirements

- The system shall be implemented using Python.
- The system shall use PyTorch for deep learning.
- The system shall be efficient enough to run on GPU if available.
- The system shall ensure reproducibility of experiments.
- The system shall maintain modular code structure (separate preprocessing, training, and evaluation).
- The system shall provide interpretable results suitable for medical analysis.
- The system shall be usable through a simple graphical interface.
---

## Dataset Requirements

- The system shall use the Augmented Alzheimer MRI Dataset from Kaggle (also includes the original dataset).
- The dataset shall be organized in class-based folders.
- The system shall handle both original and augmented data versions for experimentation.

---

## Performance Requirements

- The model should achieve reasonable classification accuracy on test data.
- Training should complete within a practical time frame depending on hardware.
