## Week 2

### What I did
- Decided on the "Augmented Alzheimer MRI Dataset" from Kaggle.
- Implemented the initial preprocessing pipeline for the original Alzheimer MRI dataset.
- Implemented image loading using PyTorch `ImageFolder` and `DataLoader`.
- Applied preprocessing steps: grayscale conversion, resize to 224×224, tensor conversion, and normalization.
- Verified that batches were loaded correctly with shape `(32, 3, 224, 224)`.
- Created the first test file to validate preprocessing output.
- Organized the project repository structure (`src`, `tests`, `docs`, `presentation`).
- Logged `exp_01` in experiment log as preprocessing validation.

### Problems faced
- Import path issues between `src/` and `tests/`.
- Initial confusion regarding grayscale MRI handling with pretrained RGB ResNet-50 input requirements.
- Git configuration problems (username/email not set).
- Push conflicts between local repository and GitHub remote version.

### Plan for next week
- Start `exp_02`: baseline model training on the OriginalDataset.
- Create `model.py` for the CNN architecture.
- Update `train.py` into a full training script.
- Train the first model and record accuracy/loss results.
- Document experiment results in experiment log.

### Version Control
- No tag created for exp_01 (preprocessing validation only)

### Updates
- Fixed a bug in test_preprocessing.py: incorrect function name (get_dataloader → get_dataloaders) 
  and missing return value unpacking. Detected using pytest in week 4.
