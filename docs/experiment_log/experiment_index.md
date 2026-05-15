
## Experiment Log Index

| ID | Date | Description | Status | Related Code |
|----|------|-------------|--------|--------------|
| exp_01 | 2026-04-18 | Dataset loading and preprocessing validation | completed | src/preprocessing.py, src/train.py, tests/test_preprocessing.py |
| exp_02 | 2026-04-25 | Baseline transfer learning experiment on OriginalDataset with train-validation split | completed | src/preprocessing.py, src/model.py, src/train.py |
| exp_03 | 2026-05-04 | Transfer learning experiment on balanced subset of AugmentedAlzheimerDataset (3000 images per class) | completed | src/preprocessing.py, src/model.py, src/train.py |
| exp_04 | 2026-05-09 | Transfer learning experiment on full AugmentedAlzheimerDataset (~40,000 images) | completed | src/preprocessing.py, src/model.py, src/train.py |
| exp_05 | 2026-05-09 | Fine-tuning layer4 of ResNet-50 with differential learning rates, stratified split, and per-class metrics | completed | src/preprocessing.py, src/model.py, src/train.py |
| exp_06 | 2026-05-11 | Deep fine-tuning layer3+layer4, VMD recall tracking, dual model checkpoints | completed | src/preprocessing.py, src/model.py, src/train.py |
| exp_07 | 2026-05-14 | Clean evaluation on OriginalDataset, dropout, weight decay | completed | src/preprocessing.py, src/model.py, src/train.py |
| exp_08 | 2026-05-14 | ReduceLROnPlateau scheduler and early stopping added | completed | src/preprocessing.py, src/model.py, src/train.py |
| exp_09 | 2026-05-15 | Training-only augmentation (RandomFlip, RandomRotation, RandomAffine) | completed | src/preprocessing.py, src/model.py, src/train.py |
| exp_09_verify | 2026-05-15 | Verification run with random_state=123 to confirm exp_09 results | completed | src/preprocessing.py, src/model.py, src/train.py |

---
