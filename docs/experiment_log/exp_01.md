# Experiment Log

This document is the **single source of truth** for all experiments conducted
in this project.

---

## Experiment Index

| ID | Date | Description | Status | Related Code |
|----|------|-------------|--------|--------------|
| exp_01 | 2026-04-18 | Dataset loading and preprocessing validation | completed | src/preprocessing.py, src/train.py, tests/test_preprocessing.py |
| exp_02 | 2026-04-25 | Baseline transfer learning experiment on OriginalDataset with train-validation split | completed | src/preprocessing.py, src/model.py, src/train.py |
| exp_03 | 2026-05-04 | Transfer learning experiment on balanced subset of AugmentedAlzheimerDataset (3000 images per class) | completed | src/preprocessing.py, src/model.py, src/train.py |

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
