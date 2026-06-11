## Week 5

### What I did
- Started and completed **exp_06: deep fine-tuning of layer3 and layer4**.
  - Unfrozen both layer3 and layer4 for deeper domain-specific fine-tuning.
  - Reduced backbone learning rate to 0.00005 to preserve pretrained features.
  - Applied 1.25x class weight boost to VeryMildDemented for early-stage recall.
  - Introduced dual checkpoint strategy: best validation accuracy and best VMD recall.
  - Best Validation Accuracy: **98.18%** at epoch 20.
  - Best VeryMildDemented Recall: **0.9939** at epoch 19.
- Identified data leakage limitation in exp_06:
  - Augmented validation set may contain synthetic copies of training images.
  - Documented as a methodological limitation in exp_06 log.
- Started and completed **exp_07: clean evaluation on OriginalDataset**.
  - Redesigned evaluation: train on AugmentedAlzheimerDataset, val/test on OriginalDataset only.
  - Split OriginalDataset 50/50 into validation (3,200) and test (3,200) sets.
  - Added dropout (0.4) before fc layer and weight decay (1e-4) to optimizer.
  - Reduced backbone learning rate to 1e-5.
  - Best Test Accuracy: **94.62%** | Best VMD Recall on test: **0.9732**.
  - Confirmed exp_06 results were inflated by ~3.5% due to data leakage.
- Started and completed **exp_08: learning rate scheduler and early stopping**.
  - Added ReduceLROnPlateau scheduler (patience=2, factor=0.5).
  - Added early stopping (patience=5) based on validation accuracy.
  - Neither mechanism triggered; training was already stable from exp_07 setup.
  - Best Test Accuracy: **94.47%** | Best VMD Recall on test: **0.9536**.
- Started and completed **exp_09: training-only augmentation**.
  - Added RandomHorizontalFlip, RandomRotation, and RandomAffine to training transform only.
  - Validation and test transforms remain deterministic.
  - Best Accuracy Model: Test Accuracy: **98.69%** | Best VMD Recall on test: **0.9857**.
  - Results improved significantly, showing that training augmentation improves generalization to original MRI images.
- Ran **exp_09_verify** run (random_state=123):
  - Confirmed val/test overlap is zero; no data leakage.
  - Best VMD Recall Model: Test Accuracy: **98.06%** | Best VMD Recall on test: **0.9830**.
  - Results remained consistent across both seeds, confirming exp_09 results are genuine.
- Generated all thesis figures using `src/generate_figures.py`:
  - Training curves for exp_05, exp_07, exp_09.
  - Confusion matrices for exp_05, exp_07 (both checkpoints), exp_09 (both checkpoints).
  - Summary bar chart comparing all experiments.
  - Output saved to `results/figures/`.
- Implemented Grad-CAM visualization script (`src/gradcam.py`):
  - Generates one heatmap per class using the final verified model checkpoint.
  - Output saved to `results/gradcam/`.
- Wrote final clean pipeline code ready for supervisor reproduction.
- Updated all experiment logs and experiment index.
- Wrote `design.md` system design document.

### Problems faced
- exp_09 first run crashed with a NameError (result_str undefined) before completing the second checkpoint evaluation. Fixed and rerun.
- Using additional augmentation on an already augmented dataset raised concerns about possible double augmentation. Added this as a project limitation.
- exp_09 per-epoch training output was lost due to the crash. Verification run output used for training curves instead.
- Training on rented GPU environments required multiple reruns due to interrupted sessions.

### Plan for next week
- Continue writing thesis report chapters.
- Finalize all documentation and repository structure.

### Version Control
- Tag: `exp_06` - deep fine-tuning layer3+layer4
- Tag: `exp_07` - clean evaluation on original dataset
- Tag: `exp_08` - scheduler and early stopping
- Tag: `exp_09` - training augmentation
- Tag: `exp_09_verify` - verification of exp_09
