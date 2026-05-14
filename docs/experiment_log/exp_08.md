## Experiment ID
`exp_08`

### Date
2026-05-14

### Objective
Improve training stability and prevent unnecessary epochs by introducing
a ReduceLROnPlateau learning rate scheduler and early stopping based on
validation accuracy. All other configuration parameters are kept identical
to exp_07 to allow direct comparison.
This experiment tests whether:
- ReduceLROnPlateau improves convergence by reducing lr when validation
  accuracy plateaus
- Early stopping prevents overfitting by halting training when no
  improvement is observed for 5 consecutive epochs
- The addition of these mechanisms produces better or more stable results
  than exp_07

---

### Configuration
- Model: ResNet-50 (pretrained)
- Transfer Learning Strategy: layer3 and layer4 unfrozen, remaining layers frozen
- Training Dataset: AugmentedAlzheimerDataset (full, 33,984 images)
- Validation Dataset: OriginalDataset (50% stratified split, 3,200 images)
- Test Dataset: OriginalDataset (50% stratified split, 3,200 images)
- Batch Size: 32
- Epochs: 20 (maximum)
- Optimizer: Adam (differential learning rates + weight decay)
  - layer3: lr = 1e-5
  - layer4: lr = 1e-5
  - fc (classifier): lr = 1e-3
  - weight_decay: 1e-4
- Scheduler: ReduceLROnPlateau (mode='max', factor=0.5, patience=2)
- Early Stopping: patience = 5 epochs (based on validation accuracy)
- Loss Function: CrossEntropyLoss with class weights
- VeryMildDemented weight boosted by 1.25x → final weight: 1.1853
- Dropout: 0.4 before final linear layer
- Random Seed: 42
- Hardware: GPU (vast.ai rented instance, CUDA)

Config file used:
N/A

---

### Method
- Same dataset setup as exp_07: train on augmented, val/test on original
- Add ReduceLROnPlateau scheduler: reduce lr by 0.5 if val accuracy does
  not improve for 2 consecutive epochs
- Add early stopping: halt training if val accuracy does not improve for
  5 consecutive epochs
- Log current learning rates every epoch to track scheduler behavior
- Save best model by overall validation accuracy → resnet50_exp08_best_acc.pth
- Save best model by VeryMildDemented recall → resnet50_exp08_best_vmd_recall.pth
- After training: evaluate both checkpoints once on test set

---

### Metrics Used
- Training Loss
- Training Accuracy
- Validation Loss
- Validation Accuracy
- VeryMildDemented Recall (tracked every epoch)
- Learning rate per epoch (backbone and fc)
- Per-class Precision, Recall, F1-score (test set)
- Confusion Matrix (test set)

---

### Results

#### Scheduler and Early Stopping Behavior
- ReduceLROnPlateau: **never triggered** — learning rate remained at
  1e-5 (backbone) and 1e-3 (fc) throughout all 20 epochs
- Early stopping: **never triggered** — validation accuracy continued
  improving through epoch 19, completing the full 20 epochs

#### Validation Results

| Metric | Best Accuracy Model | Best VMD Recall Model |
|--------|--------------------|-----------------------|
| Epoch | 19 | 15 |
| Validation Accuracy | 94.25% | 92.84% |
| VMD Recall (val) | 0.9214 | 0.9482 |

#### Test Set Results (final honest evaluation)

| Metric | Best Accuracy Model | Best VMD Recall Model |
|--------|--------------------|-----------------------|
| Epoch | 19 | 15 |
| Test Accuracy | 94.47% | 93.72% |
| VMD Recall | 0.9232 | 0.9536 |
| VMD Precision | 0.93 | 0.89 |
| VMD F1-score | 0.93 | 0.92 |

#### Per-class Results — Best Accuracy Model (test set)

| Class | Precision | Recall | F1-score | Support |
|-------|-----------|--------|----------|---------|
| MildDemented | 0.99 | 0.94 | 0.96 | 448 |
| ModerateDemented | 0.97 | 1.00 | 0.98 | 32 |
| NonDemented | 0.94 | 0.96 | 0.95 | 1,600 |
| VeryMildDemented | 0.93 | 0.92 | 0.93 | 1,120 |
| **Macro avg** | **0.96** | **0.96** | **0.96** | **3,200** |

#### Per-class Results — Best VMD Recall Model (test set)

| Class | Precision | Recall | F1-score | Support |
|-------|-----------|--------|----------|---------|
| MildDemented | 0.99 | 0.87 | 0.93 | 448 |
| ModerateDemented | 1.00 | 1.00 | 1.00 | 32 |
| NonDemented | 0.96 | 0.94 | 0.95 | 1,600 |
| VeryMildDemented | 0.89 | 0.95 | 0.92 | 1,120 |
| **Macro avg** | **0.96** | **0.94** | **0.95** | **3,200** |

#### Confusion Matrix — Best Accuracy Model (test set)

| | MildDemented | ModerateDemented | NonDemented | VeryMildDemented |
|--|--|--|--|--|
| **MildDemented** | 420 | 0 | 12 | 16 |
| **ModerateDemented** | 0 | 32 | 0 | 0 |
| **NonDemented** | 3 | 1 | 1,537 | 59 |
| **VeryMildDemented** | 1 | 0 | 85 | 1,034 |

#### Confusion Matrix — Best VMD Recall Model (test set)

| | MildDemented | ModerateDemented | NonDemented | VeryMildDemented |
|--|--|--|--|--|
| **MildDemented** | 389 | 0 | 12 | 47 |
| **ModerateDemented** | 0 | 32 | 0 | 0 |
| **NonDemented** | 2 | 0 | 1,510 | 88 |
| **VeryMildDemented** | 0 | 0 | 52 | 1,068 |

Raw outputs saved in:
```text
resnet50_exp08_best_acc.pth
resnet50_exp08_best_vmd_recall.pth
```

---

### Observations
- The ReduceLROnPlateau scheduler never triggered throughout training,
  indicating that validation accuracy improved consistently enough that
  no lr reduction was necessary. This suggests the learning rate chosen
  in exp_07 (1e-5 backbone, 1e-3 fc) was already well-calibrated.
- Early stopping never triggered, confirming that the model continued
  learning through all 20 epochs without stagnation.
- Test accuracy (94.47%) is marginally lower than exp_07 (94.62%),
  and VMD recall (0.9232) is also slightly lower than exp_07 (0.9286)
  for the best accuracy checkpoint.
- For the best VMD recall checkpoint, test accuracy (93.72%) is slightly
  higher than exp_07 (93.56%), while VMD recall (0.9536) is lower than
  exp_07 (0.9732).
- Overall, exp_08 results are consistent with exp_07, with no meaningful
  improvement or degradation. The addition of scheduler and early stopping
  had no practical effect on this training run since neither mechanism
  triggered.
- The main confusion remains between NonDemented and VeryMildDemented,
  consistent with all previous experiments and with the clinical difficulty
  of distinguishing these two stages.

---

### Version Control
- Tag: `exp_08`

---

### Decision
- exp_08 confirms that the training setup from exp_07 was already stable
  and well-configured. The scheduler and early stopping are valid additions
  to the codebase for future use but did not change outcomes here.
- exp_07 remains the stronger result for the thesis due to higher VMD recall
  on the test set (0.9732 vs 0.9536).
- For exp_09: trying better medical augmentation.

---

### Relation to Paper
- [x] Included in paper
- [x] Used for ablation
- [ ] Background only