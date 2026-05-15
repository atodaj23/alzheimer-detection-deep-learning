## Week 5

### What I did
- Completed **exp_06**: deep fine-tuning of layer3 and layer4. Added dual checkpoint saving for best validation accuracy and best VeryMildDemented recall. Best validation accuracy: **98.18%**, best VMD recall: **0.9939**.
- Identified data leakage limitation in exp_06: augmented validation set may contain synthetic copies of training images, inflating reported accuracy.
- Completed **exp_07**: redesigned evaluation methodology — train on AugmentedAlzheimerDataset, validate and test on OriginalDataset only (50/50
  stratified split). Added dropout (0.4) and weight decay (1e-4). Best test accuracy: **94.62%**, best VMD recall on test: **0.9732**.
- Completed **exp_08**: added ReduceLROnPlateau scheduler (patience=2) and early stopping (patience=5) to improve training stability and prevent overfitting. During training, neither mechanism was triggered, suggesting that
- the exp_07 configuration was already stable .
- Completed **exp_09**: added medically reasonable training-only augmentation (RandomHorizontalFlip, RandomRotation, RandomAffine) to investigate whether more augmentation alone could improve generalization on original MRI images.. Best test accuracy:
  **98.25%**, best VMD recall: **0.9830**.Results improved significantly compared to exp_07, showing better generalization to original MRI images.
- Ran **exp_09_verify** (random_state=123) to confirm results are not split-dependent. Confirmed no overlap between validation and test sets. Results consistent
  across both seeds.
- Generated all thesis figures: training curves, confusion matrices, and summary bar chart for all experiments.
- Implemented Grad-CAM visualization script producing one heatmap per class using the final verified model checkpoint.
- Wrote final clean pipeline code (train.py, model.py, preprocessing.py).

### Problems faced
- exp_09 first run crashed with a NameError (result_str undefined) before completing the second checkpoint evaluation. Fixed and rerun.
- Using additional augmentation on an already augmented dataset raised concerns about possible double augmentation. Added this as a project limitation.
- exp_09 per-epoch training output was lost due to the crash. Verification run output used for training curves instead.
- Training on rented GPU environments required multiple reruns due to interrupted sessions.

### Plan for next week
- Continue writing thesis report chapters.
- Finalize all documentation and repository structure.

### Version Control
- Tag: `exp_06` — deep fine-tuning layer3+layer4
- Tag: `exp_07` — clean evaluation on original dataset
- Tag: `exp_08` — scheduler and early stopping
- Tag: `exp_09` — training augmentation
- Tag: `exp_09_verify` — verification of exp_09
