# Experiment Log

This document is the **single source of truth** for all experiments conducted
in this project.

---

## Experiment Index

| ID | Date | Description | Status | Related Code |
|----|------|-------------|--------|--------------|
| exp_01 | 2026-04-18 | Dataset loading and preprocessing validation | completed | src/preprocessing.py, src/train.py, tests/test_preprocessing.py |
| exp_02 | 2026-04-25 | Baseline transfer learning experiment on OriginalDataset with train-validation split | completed | src/preprocessing.py, src/model.py, src/train.py |

---

## Experiment ID
`exp_01`

### Date
2026-04-18

### Objective
Verify that MRI dataset is correctly loaded and preprocessed using PyTorch DataLoader.

This experiment tests whether:
- Images are correctly resized to 224×224
- Images are correctly converted to 3-channel tensors
- Data pipeline works without errors before model training

---

### Configuration
- Model: None (preprocessing only)
- Dataset / Scenario: Alzheimer MRI OriginalDataset (Kaggle)
- Random seed: Not applied (not required for preprocessing test)

Config file used:
N/A (preprocessing-only experiment)

---

### Method
- Load dataset using `torchvision.datasets.ImageFolder`
- Apply preprocessing pipeline:
  - Grayscale conversion (3 channels)
  - Resize to 224×224
  - Tensor conversion
  - Normalization
- Create DataLoader with batch size 32
- Extract one batch and inspect tensor shape
- Run unit test to validate output dimensions

---

### Metrics Used
- Data shape correctness (qualitative validation)
- Pipeline execution success (no runtime errors)

---

### Results
Summary of quantitative results.

| Metric | Value |
|------|-------|
| Image Shape | torch.Size([32, 3, 224, 224]) |
| Label Shape | torch.Size([32]) |
| Errors | None |

Raw outputs saved in:
N/A (no files generated in exp_01)

---

### Observations
- Dataset loads correctly using ImageFolder
- Preprocessing successfully converts images to 3-channel tensors
- Batch loading works as expected
- No data corruption or format issues detected

---

### Decision
- Keep preprocessing pipeline as final for baseline experiments
- Proceed to model training (exp_02)

---

### Relation to Paper
- [ ] Included in paper
- [ ] Used for ablation
- [x] Background only

## Experiment ID
`exp_02`

### Date
2026-04-25

### Objective
Train a baseline deep learning model on the Alzheimer MRI OriginalDataset and obtain a reliable validation result before using the augmented dataset.

This experiment tests whether:
- A pretrained CNN can learn meaningful MRI features from the original dataset  
- The preprocessing pipeline from exp_01 can be extended for training experiments  
- A train-validation split gives realistic performance estimates  
- Class weighting helps reduce class imbalance effects  

---

### Configuration
- Model: ResNet-50 (pretrained)
- Transfer Learning Strategy: frozen feature extractor, train final layer only
- Dataset: Alzheimer MRI OriginalDataset (Kaggle)
- Classes:
  - MildDemented
  - ModerateDemented
  - NonDemented
  - VeryMildDemented
- Train / Validation Split: 80% / 20%
- Batch Size: 32
- Epochs: 5
- Optimizer: Adam
- Learning Rate: 0.001
- Loss Function: CrossEntropyLoss with class weights
- Random Seed: 42

Config file used:
N/A 

---

### Method
- Load OriginalDataset using ImageFolder
- Use preprocessing pipeline from exp_01:
- Extend preprocessing pipeline to include:
  - train / validation split
  - train_loader
  - val_loader
- Load pretrained ResNet-50
- Freeze pretrained backbone layers
- Replace final fully connected layer for 4-class classification
- Compute class weights from dataset distribution
- Train model for 5 epochs
- Evaluate validation performance after each epoch
- Save best model checkpoint using highest validation accuracy

---

### Metrics Used
- Training Loss
- Training Accuracy
- Validation Loss
- Validation Accuracy

---

### Results
Summary of quantitative results.

| Metric | Value |
|------|-------|
| Best Validation Accuracy | 60.39% |
| Best Epoch | 2 |
| Training Accuracy at Best Epoch | 56.48% |
| Validation Loss at Best Epoch | 1.1730 |


Raw outputs saved in:
```text
resnet50_original_dataset.pth
```

---

### Observations
- Validation accuracy increased during the first two epochs, then stabilized.
- The model learned useful patterns but overall performance was limited.
- OriginalDataset is relatively small and imbalanced.
- ModerateDemented class had very few samples, likely affecting results.
- This experiment provides a realistic baseline for comparison with the augmented dataset.

---

### Decision
- Keep as official baseline experiment on OriginalDataset
- Use this result as comparison point for exp_03
- Proceed to training on AugmentedAlzheimerDataset
- Later include confusion matrix and per-class metrics for thesis report

---

### Relation to Paper
- [x] Included in paper
- [x] Used for ablation
- [ ] Background only
