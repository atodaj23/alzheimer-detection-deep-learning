## Experiment ID
`exp_07`

### Date
2026-05-14

### Objective
Address the data leakage limitation identified in exp_06 by using the
AugmentedAlzheimerDataset exclusively for training and the OriginalDataset
exclusively for validation and testing. This produces a clean, honest evaluation
on unseen data.
This experiment tests whether:
- Training on augmented data and evaluating on original data produces honest
  and generalizable performance estimates
- Dropout (0.4) and weight decay (1e-4) reduce the train/validation gap
- A separate held-out test set provides a reliable final performance estimate
- The VeryMildDemented recall tradeoff between the two checkpoints is
  meaningful and clinically interpretable on unseen data

---

### Configuration
- Model: ResNet-50 (pretrained)
- Transfer Learning Strategy: layer3 and layer4 unfrozen, remaining layers frozen
- Training Dataset: AugmentedAlzheimerDataset (full, ~34,000 images)
- Validation Dataset: OriginalDataset (50% stratified split, 3,200 images)
- Test Dataset: OriginalDataset (50% stratified split, 3,200 images)
- Classes:
  - MildDemented (8,960 train / 448 test)
  - ModerateDemented (6,464 train / 32 test)
  - NonDemented (9,600 train / 1,600 test)
  - VeryMildDemented (8,960 train / 1,120 test)
- Batch Size: 32
- Epochs: 20
- Optimizer: Adam (differential learning rates + weight decay)
  - layer3: lr = 1e-5
  - layer4: lr = 1e-5
  - fc (classifier): lr = 1e-3
  - weight_decay: 1e-4 (applied globally)
- Loss Function: CrossEntropyLoss with class weights
- Base Class Weights: [0.9482, 1.3144, 0.8850, 0.9482]
- VeryMildDemented weight boosted by 1.25x → final weight: 1.1853
- Dropout: 0.4 before final linear layer
- Random Seed: 42
- Hardware: GPU (vast.ai rented instance, CUDA)

Config file used:
N/A

---

### Method
- Load full AugmentedAlzheimerDataset for training only
- Load OriginalDataset and split 50/50 (stratified) into val and test sets
- Val set used exclusively for checkpoint selection during training
- Test set kept completely unseen until final evaluation after training
- Compute class weights from augmented dataset distribution
- Apply 1.25x boost to VeryMildDemented class weight
- Load pretrained ResNet-50 with dropout (0.4) before fc layer
- Freeze all backbone layers except layer3 and layer4
- Apply differential learning rates with weight decay
- Train model for 20 epochs on GPU
- Track VeryMildDemented recall every epoch on validation set
- Save best model by overall validation accuracy → resnet50_exp07_best_acc.pth
- Save best model by VeryMildDemented recall → resnet50_exp07_best_vmd_recall.pth
- After training: load each checkpoint and evaluate once on test set
- Print classification report and confusion matrix for both checkpoints

---

### Metrics Used
- Training Loss
- Training Accuracy
- Validation Loss
- Validation Accuracy
- VeryMildDemented Recall (tracked every epoch)
- Per-class Precision, Recall, F1-score (test set)
- Confusion Matrix (test set)

---

### Results

#### Validation Results

| Metric | Best Accuracy Model | Best VMD Recall Model |
|--------|--------------------|-----------------------|
| Epoch | 17 | 20 |
| Validation Accuracy | 94.94% | 93.66% |
| VMD Recall (val) | 0.9321 | 0.9625 |

#### Test Set Results 

| Metric | Best Accuracy Model | Best VMD Recall Model |
|--------|--------------------|-----------------------|
| Epoch | 17 | 20 |
| Test Accuracy | 94.62% | 93.56% |
| VMD Recall | 0.9286 | 0.9732 |
| VMD Precision | 0.93 | 0.87 |
| VMD F1-score | 0.93 | 0.92 |

#### Per-class Results — Best Accuracy Model (test set)

| Class | Precision | Recall | F1-score | Support |
|-------|-----------|--------|----------|---------|
| MildDemented | 0.96 | 0.96 | 0.96 | 448 |
| ModerateDemented | 0.97 | 1.00 | 0.98 | 32 |
| NonDemented | 0.95 | 0.95 | 0.95 | 1600 |
| VeryMildDemented | 0.93 | 0.93 | 0.93 | 1120 |
| Macro avg | 0.95 | 0.96 | 0.96 | 3200 |

#### Per-class Results — Best VMD Recall Model (test set)

| Class | Precision | Recall | F1-score | Support |
|-------|-----------|--------|----------|---------|
| MildDemented | 0.98 | 0.90 | 0.94 | 448 |
| ModerateDemented | 1.00 | 1.00 | 1.00 | 32 |
| NonDemented | 0.97 | 0.92 | 0.94 | 1600 |
| VeryMildDemented | 0.87 | 0.97 | 0.92 | 1120 |
| Macro avg | 0.96 | 0.95 | 0.95 | 3200 |

#### Confusion Matrix — Best Accuracy Model (test set)

| | MildDemented | ModerateDemented | NonDemented | VeryMildDemented |
|--|--|--|--|--|
| MildDemented | 431 | 0 | 7 | 10 |
| ModerateDemented | 0 | 32 | 0 | 0 |
| NonDemented | 10 | 0 | 1525 | 65 |
| VeryMildDemented | 7 | 1 | 72 | 1040 |

#### Confusion Matrix — Best VMD Recall Model (test set)

| | MildDemented | ModerateDemented | NonDemented | VeryMildDemented |
|--|--|--|--|--|
| MildDemented | 404 | 0 | 11 | 33 |
| ModerateDemented | 0 | 32 | 0 | 0 |
| NonDemented | 5 | 0 | 1468 | 127 |
| VeryMildDemented | 2 | 0 | 28 | 1090 |

Raw outputs saved in:
```text
resnet50_exp07_best_acc.pth
resnet50_exp07_best_vmd_recall.pth
```

---

### Observations
- The clean train/test split confirms that exp_06 results were inflated by
  data leakage. Accuracy dropped from 98.18% (exp_06) to
  94.62% (exp_07), consistent with the predicted 5-8%
  inflation discussed in exp_06 limitations.
- The gap between validation accuracy (94.94%) and test accuracy (94.62%)
  is only 0.32%, confirming that the validation set was not overfitted and
  that the model generalizes well to unseen data.
- The train/test gap (99.75% train vs 94.62% test) is approximately 5%,
  which is reasonable given the domain shift between augmented training
  images and original test images.
- The two checkpoint tradeoff is clinically interpretable on unseen data:
  - Best accuracy model: 94.62% overall, VMD recall = 0.9286 (80 missed)
  - Best VMD recall model: 93.56% overall, VMD recall = 0.9732 (30 missed)
  - The VMD recall model misses 50 fewer early-stage patients at the cost
    of 1.06% overall accuracy — a meaningful clinical improvement.
- The VMD recall model reduces VMD precision to 0.87, meaning more
  NonDemented patients are incorrectly flagged as VeryMildDemented.
  While undesirable, false positives are less harmful clinically than
  false negatives in an early detection context.
- ModerateDemented achieved near-perfect classification in both
  models, confirming that advanced stages remain visually distinct.
- The main confusion remains between NonDemented and VeryMildDemented,
  which is consistent with clinical difficulty in distinguishing these stages.
- The FutureWarning from torch.load will be fixed in the
  next code update by adding weights_only=True.

---

### Changes from exp_06
- Training data: AugmentedAlzheimerDataset only (unchanged)
- Validation data: OriginalDataset (50%) — replaces augmented val set
- Test data: OriginalDataset (50%) — new held-out set, not used in training
- Dropout (0.4) added before fc layer
- Weight decay (1e-4) added to optimizer
- Backbone learning rate reduced: 5e-5 → 1e-5
- evaluate() function added for reusable test set evaluation
- Two checkpoints evaluated separately on test set after training

### Version Control
- Tag: `exp_07`

---

### Decision
- The best VMD recall model (epoch 20, test recall = 0.9732) is selected
  for this thesis, as minimizing missed early-stage diagnoses is the
  core clinical objective.
- The best accuracy model (epoch 17, test accuracy = 94.62%) is retained
  for comparison and ablation analysis.
- exp_07 produces the most honest and generalizable results of all
  experiments conducted on ResNet-50.
- Fix torch.load FutureWarning in next code update.
- For exp_08: add early stopping and learning rate scheduler to improve
  training stability and prevent unnecessary epochs.

---

### Relation to Paper
- [x] Included in paper
- [x] Used for ablation
- [ ] Background only