## Week 4

### What I did
- Started and completed **exp_03: training on a balanced subset of AugmentedAlzheimerDataset**.
- Extended `preprocessing.py` to support large datasets:
  - Implemented a balanced subset selection function using class-wise indexing.
  - Allowed selection of a fixed number of samples per class (`samples_per_class` parameter).
  - Ensured equal representation of all classes to remove imbalance effects.
- Configured subset size:
  - Selected 3000 images per class, resulting in 12,000 total images.
  - This was chosen as a compromise between computational feasibility and dataset richness.
- Updated `train.py` for augmented dataset training:
  - Changed dataset path to `AugmentedAlzheimerDataset`.
  - Enabled subset mode with balanced sampling.
  - Adjusted training pipeline to handle larger data volume.
  - Updated model saving path (`resnet50_augmented_subset.pth`).
- Executed training on augmented subset:
  - Verified correct loading and preprocessing of larger dataset.
  - Completed full 5 epochs successfully on CPU.
- Obtained results:
  - Best Validation Accuracy: **68.17%**
  - Best Epoch: **5**
- Compared results with exp_02 baseline:
  - Observed improvement from **60.39% → 68.17%**
  - Confirmed that augmentation and increased data size improve generalization.
- Analyzed training behavior:
  - Validation accuracy increased steadily across epochs, unlike exp_02 where it plateaued early.
  - Training accuracy and validation accuracy were closer, indicating better generalization.
  - Balanced dataset reduced bias toward dominant classes.
- Identified methodological insight:
  - exp_01 and exp_02 (OriginalDataset) successfully established a baseline.
  - exp_03a demonstrates the impact of data augmentation and dataset balancing.
- Updated `experiment-log.md` with exp_03:
  - Clearly marked as intermediate experiment (subset-based).
  - Documented dataset size, configuration, and results.
- Committed all changes to GitHub and created a tag (`exp_03a`) for version control.
- Maintained structured workflow across experiments to ensure reproducibility and comparability.

### Problems faced
- Initial mismatch between number of returned values in `get_dataloaders()` caused runtime errors and required debugging.
- Managing large dataset on CPU required reducing dataset size to a manageable subset.
- Ensuring subset was balanced required careful implementation to avoid bias.
- Training time increased significantly compared to exp_02 due to larger dataset size.
- Handling Python cache (`__pycache__`) and ensuring correct file versions were executed required debugging.

### Plan for next week
- Proceed to exp_04: training on full AugmentedAlzheimerDataset.
- Remove subset limitation if hardware allows, or increase subset size further.
- Compare exp_02, exp_03, and exp_04 results in detail.
- Add additional evaluation metrics (precision, recall, confusion matrix).
- Begin integration of Grad-CAM for model interpretability.
- Start preparing figures and visualizations for final thesis report.
