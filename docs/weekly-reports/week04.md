## Week 4

### What I did
- Started and completed **exp_03: training on a balanced subset of AugmentedAlzheimerDataset**.
- Extended `preprocessing.py` to support large datasets:
  - Implemented a balanced subset selection function using class-wise indexing.
  - Allowed selection of a fixed number of samples per class (`samples_per_class` parameter).
  - Ensured equal representation of all classes to remove imbalance effects.
- Configured subset size:
  - Selected 3000 images per class, resulting in 12,000 total images.
  - This size was selected to balance training time and dataset diversity.
- Updated `train.py` for augmented dataset training:
  - Changed dataset path to `AugmentedAlzheimerDataset`.
  - Enabled subset mode with balanced sampling.
  - Updated model saving path (`resnet50_augmented_subset.pth`).
- Executed training on augmented subset on CPU:
  - Completed full 5 epochs successfully.
  - Best Validation Accuracy: **68.17%** at epoch 5.
- Compared results with exp_02 baseline:
  - Observed improvement from **60.39% → 68.17%**.
  - Confirmed that augmentation and balanced data improve generalization.
- Started and completed **exp_04: training on full AugmentedAlzheimerDataset**.
  - Rented GPU instance on vast.ai to handle full dataset (~34,000 images).
  - Trained ResNet-50 on full augmented dataset for 5 epochs.
  - Best Validation Accuracy: **69.35%** at epoch 5.
  - The small improvement over exp_03 (68.17% → 69.35%) suggested that the frozen backbone was reaching its performance limit.
- Started and completed **exp_05: fine-tuning layer4 of ResNet-50**.
  - Unfrozen layer4 for domain-specific fine-tuning.
  - Applied differential learning rates (layer4: 0.0001, fc: 0.001).
  - Switched to stratified train/validation split.
  - Added per-class metrics: precision, recall, F1-score, confusion matrix.
  - Best Validation Accuracy: **94.59%** at epoch 10.
  - Dramatic improvement over exp_04 (69.35% → 94.59%), confirming fine-tuning is critical.
- Updated experiment log with exp_03, exp_04 and exp_05 results.
- Committed all changes to GitHub and created tags for version control.

### Problems faced
- Initial mismatch between number of returned values in `get_dataloaders()` caused runtime errors and required debugging.
- Managing large dataset on CPU required reducing dataset size to a manageable subset for exp_03.
- Training time increased significantly compared to exp_02 due to larger dataset size.
- Full dataset training (exp_04) required renting a GPU instance due to hardware limitations.

### Plan for next week
- Start exp_06: fine-tuning layer 3 as well.
- Add another model checkpoint: best VeryMildDemented recall, since it is the focus of the thesis.
- Begin writing the final thesis documentation.

### Version Control
- Tag: `exp_03` - augmented subset training
- Tag: `exp_04` - full augmented dataset training
- Tag: `exp_05` - fine-tuning layer4
