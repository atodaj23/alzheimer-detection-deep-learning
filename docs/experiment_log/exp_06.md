## Experiment ID
`exp_06`

### Date
2026-05-10

### Objective
Improve classification performance for the VeryMildDemented class by unfreezing
both layer3 and layer4 of ResNet-50 for deeper domain-specific fine-tuning, while
applying a conservative class weight boost and tracking two model checkpoints:
one optimized for overall validation accuracy and one for VeryMildDemented recall.

This experiment tests whether:
- Unfreezing layer3 in addition to layer4 allows the model to learn more
  MRI-specific mid-level features
- A conservative VeryMildDemented weight boost (1.25x) improves early-stage
  recall without significantly hurting precision
- Tracking two separate checkpoints reveals the tradeoff between overall
  accuracy and clinically critical recall
- 20 epochs with a very low learning rate allows stable convergence without
  destroying pretrained features

---

### Configuration
- Model: ResNet-50 (pretrained)
- Transfer Learning Strategy: layer3 and layer4 unfrozen, remaining layers frozen
- Dataset: AugmentedAlzheimerDataset (full, no subset)
- Total Dataset Size: ~40,000 images
- Classes:
  - MildDemented (8,960)
  - ModerateDemented (6,464)
  - NonDemented (9,600)
  - VeryMildDemented (8,960)
- Train / Validation Split: 80% / 20% (stratified)
- Batch Size: 32
- Epochs: 20
- Optimizer: Adam (differential learning rates)
  - layer3: lr = 0.00005
  - layer4: lr = 0.00005
  - fc (classifier): lr = 0.001
- Loss Function: CrossEntropyLoss with class weights
- Base Class Weights: [0.9482, 1.3144, 0.8850, 0.9482]
- VeryMildDemented weight boosted by 1.25x → final weight: 1.1853
- Random Seed: 42
- Hardware: GPU (vast.ai rented instance, CUDA)

Config file used:
N/A

---

### Method
- Load full AugmentedAlzheimerDataset using ImageFolder
- Apply stratified train/validation split to ensure equal class representation
- Compute class weights from dataset distribution
- Apply 1.25x boost to VeryMildDemented class weight
- Load pretrained ResNet-50
- Freeze all backbone layers except layer3 and layer4
- Replace final fully connected layer for 4-class classification
- Apply differential learning rates: very low for layer3 and layer4, higher for fc
- Train model for 20 epochs on GPU
- Track VeryMildDemented recall every epoch using custom recall function
- Save best model by overall validation accuracy → resnet50_exp06_best_acc.pth
- Save best model by VeryMildDemented recall → resnet50_exp06_best_vmd_recall.pth
- Print classification report and confusion matrix at end of training

---

### Metrics Used
- Training Loss
- Training Accuracy
- Validation Loss
- Validation Accuracy
- VeryMildDemented Recall (tracked every epoch)
- Per-class Precision, Recall, F1-score
- Confusion Matrix

---

### Results

| Metric | Best Accuracy Model | Best VMD Recall Model |
|--------|--------------------|-----------------------|
| Epoch | 20 | 19 |
| Validation Accuracy | 98.18% | 97.23% |
| VeryMildDemented Recall | 0.9559 | 0.9939 |
| Save Path | resnet50_exp06_best_acc.pth | resnet50_exp06_best_vmd_recall.pth |

#### Per-class Results (last epoch)

| Class | Precision | Recall | F1-score | Support |
|-------|-----------|--------|----------|---------|
| MildDemented | 0.99 | 1.00 | 0.99 | 1792 |
| ModerateDemented | 1.00 | 1.00 | 1.00 | 1293 |
| NonDemented | 0.97 | 0.98 | 0.97 | 1920 |
| VeryMildDemented | 0.98 | 0.96 | 0.97 | 1792 |
| **Macro avg** | **0.98** | **0.98** | **0.98** | **6797** |

#### Confusion Matrix (last epoch)

| | MildDemented | ModerateDemented | NonDemented | VeryMildDemented |
|--|--|--|--|--|
| **MildDemented** | 1784 | 1 | 2 | 5 |
| **ModerateDemented** | 0 | 1290 | 2 | 1 |
| **NonDemented** | 7 | 0 | 1886 | 27 |
| **VeryMildDemented** | 19 | 0 | 60 | 1713 |

Raw outputs saved in:
```text
resnet50_exp06_best_acc.pth
resnet50_exp06_best_vmd_recall.pth
```

---

### Observations
- Unfreezing layer3 in addition to layer4 produced further improvement over
  exp_05: overall accuracy improved from 94.59% to 98.18%.
- The two checkpoint strategy clearly reveals the accuracy/recall tradeoff:
  - Epoch 20 (best accuracy): 98.18% overall, VMD recall = 0.9559
  - Epoch 19 (best VMD recall): 97.23% overall, VMD recall = 0.9939
- At epoch 19, only 11 out of 1792 VeryMildDemented patients were missed,
  which is clinically significant for early detection.
- The confusion matrix shows the main remaining errors are between
  NonDemented and VeryMildDemented (60 cases), which is consistent
  with clinical findings where these two stages are hardest to distinguish.
- ModerateDemented achieved perfect classification (1.00 F1), confirming
  that advanced stages are visually distinct and easy to classify.
- The 1.25x VMD weight boost improved recall without significantly hurting
  precision (0.98), confirming the conservative multiplier was appropriate.
- Training accuracy (99.81%) vs validation accuracy (98.18%) gap of 1.63%
  indicates minimal overfitting despite deep fine-tuning.

---

### Limitations
- **Data leakage risk:** The AugmentedAlzheimerDataset contains synthetic
  copies of original MRI images. Since splitting is performed after
  augmentation, augmented versions of the same original image may appear
  in both train and validation sets, potentially inflating reported accuracy.
- **No independent test set:** Validation accuracy has been used for
  checkpoint selection across all experiments, meaning true generalization
  on completely unseen data has not been measured.

---

### Changes from exp_05
- Deep fine-tuning: layer3 unfrozen in addition to layer4
- Learning rate: reduced to 0.00005 for both layer3 and layer4 (was 0.0001)
- Epochs: 10 → 20
- VeryMildDemented class weight boosted by 1.25x
- Two model checkpoints saved: best accuracy and best VMD recall
- VMD recall tracked and printed every epoch

---

### Version Control
- Tag: `exp_06`

---

### Decision
- The best VMD recall model (epoch 19, recall = 0.9939) is selected as the
  primary model for this thesis, as the clinical objective prioritizes
  minimizing missed early-stage diagnoses.
- The best accuracy model (epoch 20, 98.18%) is retained for comparison.
- For exp_07, the following improvements will address the limitations above:
  - Train on AugmentedAlzheimerDataset, validate and test on OriginalDataset
    only (50%/50% split) — eliminating data leakage from evaluation
  - Add dropout (0.4) before fc layer and weight decay (1e-4) to optimizer
  - Reduce backbone lr to 1e-5, keep fc at 1e-3
  - Add separate test set for final honest evaluation

---

### Relation to Paper
- [x] Included in paper
- [x] Used for ablation
- [ ] Background only