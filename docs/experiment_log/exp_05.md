## Experiment ID
`exp_05`

### Date
2026-05-09

### Objective
Improve classification performance by unfreezing the last residual block (layer4)
of ResNet-50 for domain-specific fine-tuning, while introducing differential
learning rates, stratified train-validation split, and per-class evaluation metrics.
This experiment tests whether:
- Fine-tuning deeper layers allows the model to learn MRI-specific features
- Differential learning rates improve stability during fine-tuning
- Stratified splitting ensures fair class representation in evaluation
- Per-class metrics reveal clinically relevant performance differences

---

### Configuration
- Model: ResNet-50 (pretrained)
- Transfer Learning Strategy: layer4 unfrozen for fine-tuning, remaining layers frozen
- Dataset: AugmentedAlzheimerDataset (full, no subset)
- Total Dataset Size: ~40,000 images
- Classes:
  - MildDemented (8,960)
  - ModerateDemented (6,464)
  - NonDemented (9,600)
  - VeryMildDemented (8,960)
- Train / Validation Split: 80% / 20% (stratified)
- Batch Size: 32
- Epochs: 10
- Optimizer: Adam (differential learning rates)
  - layer4: lr = 0.0001
  - fc (classifier): lr = 0.001
- Loss Function: CrossEntropyLoss with class weights
- Class Weights: [0.9482, 1.3144, 0.8850, 0.9482]
- Random Seed: 42
- Hardware: GPU (vast.ai rented instance, CUDA)

Config file used:
N/A

---

### Method
- Load full AugmentedAlzheimerDataset using ImageFolder
- Apply stratified train/validation split to ensure equal class representation
- Load pretrained ResNet-50
- Freeze all backbone layers except layer4
- Replace final fully connected layer for 4-class classification
- Apply differential learning rates: lower for layer4, higher for fc layer
- Compute class weights from dataset distribution
- Train model for 10 epochs on GPU
- Evaluate validation performance after each epoch
- Save best model checkpoint using highest validation accuracy
- Print classification report and confusion matrix at end of training

---

### Metrics Used
- Training Loss
- Training Accuracy
- Validation Loss
- Validation Accuracy
- Per-class Precision, Recall, F1-score
- Confusion Matrix

---

### Results

| Metric | Value |
|--------|-------|
| Best Validation Accuracy | 94.59% |
| Best Epoch | 10 |
| Training Accuracy at Best Epoch | 99.44% |
| Validation Loss at Best Epoch | 0.1754 |

#### Per-class Results

| Class | Precision | Recall | F1-score | Support |
|-------|-----------|--------|----------|---------|
| MildDemented | 0.97 | 0.96 | 0.97 | 1792 |
| ModerateDemented | 0.99 | 0.99 | 0.99 | 1293 |
| NonDemented | 0.91 | 0.94 | 0.93 | 1920 |
| VeryMildDemented | 0.92 | 0.90 | 0.91 | 1792 |
| **Macro avg** | **0.95** | **0.95** | **0.95** | **6797** |

#### Confusion Matrix

|  | MildDemented | ModerateDemented | NonDemented | VeryMildDemented |
|--|--|--|--|--|
| **MildDemented** | 1723 | 2 | 35 | 32 |
| **ModerateDemented** | 5 | 1284 | 1 | 3 |
| **NonDemented** | 15 | 3 | 1805 | 97 |
| **VeryMildDemented** | 32 | 2 | 141 | 1617 |

Raw outputs saved in:
```text
resnet50_exp05.pth
```

---

### Observations
- Fine-tuning layer4 produced a dramatic improvement in validation accuracy:
  69.35% (exp_04) → 94.59% (exp_05), confirming that allowing the model to
  learn MRI-specific features is critical.
- ModerateDemented achieved the highest performance (F1: 0.99), likely due to
  its visually distinct features at an advanced stage of the disease.
- From a clinical perspective, **VeryMildDemented is the most critical class**
  for early Alzheimer's detection. The model achieved a recall of 0.90 for this
  class, meaning 10% of early-stage patients are missed (false negatives).
- The confusion matrix reveals that 141 VeryMildDemented cases were
  misclassified as NonDemented — the most dangerous error type clinically,
  as it would result in a missed early diagnosis.
- Similarly, 97 NonDemented cases were classified as VeryMildDemented, which
  while less dangerous, would cause unnecessary concern and follow-up.
- The gap between training accuracy (99.44%) and validation accuracy (94.59%)
  indicates mild overfitting beginning around epoch 3-4, though validation
  accuracy continued improving through epoch 10.
- Validation accuracy had not plateaued at epoch 10, suggesting further
  improvement may be possible with additional epochs.

---

### Changes from exp_04
- Fine-tuning: layer4 unfrozen (previously fully frozen backbone)
- Learning rate: reduced to 0.0001 for layer4, 0.001 for fc (differential rates)
- Epochs: 5 → 10
- Split: random_split → stratified split
- DataLoader: added num_workers=4, pin_memory=True for faster GPU loading
- Added per-class metrics: precision, recall, F1-score, confusion matrix
- Save path: resnet50_exp05.pth

---

### Version Control
- Tag: `exp_05`

---

### Decision
- Keep as best performing experiment to date.
- For exp_06: increase class weight for VeryMildDemented to improve recall
  on the most clinically critical class, even at the cost of some overall accuracy.
- Consider running more epochs (15-20) to determine if validation accuracy
  continues improving.

---

### Relation to Paper
- [x] Included in paper
- [x] Used for ablation
- [ ] Background only
