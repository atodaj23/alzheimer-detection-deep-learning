## Experiment ID
`exp_01`

### Date
2026-04-18

### Objective
Verify that the MRI dataset can be loaded and preprocessed correctly using PyTorch DataLoader.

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
- Successful pipeline execution without runtime errors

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

### Update (2026-05-09)
- Fixed test file: function name corrected to `get_dataloaders`, return values unpacked properly.
- Test now passes with `python -m pytest tests/test_preprocessing.py`.

---

### Relation to Paper
- [ ] Included in paper
- [ ] Used for ablation
- [x] Background only
