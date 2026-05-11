## Experiment ID
`exp_04`

### Date
2026-05-09

### Objective
Train a deep learning model on the full AugmentedAlzheimerDataset to evaluate
whether using the complete dataset improves performance over the balanced subset
used in exp_03.
This experiment tests whether:
- Training on the full dataset (40,000 images) improves generalization over a subset
- The model can scale to a significantly larger data volume
- Performance gains from more data justify the increased training time

---

### Configuration
- Model: ResNet-50 (pretrained)
- Transfer Learning Strategy: frozen feature extractor, train final layer only
- Dataset: AugmentedAlzheimerDataset (full, no subset)
- Total Dataset Size: ~40,000 images
- Classes:
  - MildDemented (8,960)
  - ModerateDemented (6,464)
  - NonDemented (9,600)
  - VeryMildDemented (8,960)
- Train / Validation Split: 80% / 20%
- Batch Size: 32
- Epochs: 5
- Optimizer: Adam
- Learning Rate: 0.001
- Loss Function: CrossEntropyLoss with class weights
- Class Weights: [0.9482, 1.3144, 0.8850, 0.9482]
- Random Seed: 42
- Hardware: GPU (vast.ai rented instance, CUDA)

Config file used:
N/A

---

### Method
- Load full AugmentedAlzheimerDataset using ImageFolder
- Use preprocessing pipeline from exp_01
- No subset — full dataset used for training
- Compute class weights from dataset distribution
- Load pretrained ResNet-50
- Freeze pretrained backbone layers
- Replace final fully connected layer for 4-class classification
- Train model for 5 epochs on GPU
- Evaluate validation performance after each epoch
- Save best model checkpoint using highest validation accuracy

---

### Metrics Used
- Training Loss
- Training Accuracy
- Validation Loss
- Validation Accuracy

---

### Results

| Metric | Value |
|--------|-------|
| Best Validation Accuracy | 69.35% |
| Best Epoch | 5 |
| Training Accuracy at Best Epoch | 70.38% |
| Validation Loss at Best Epoch | 0.7217 |

Raw outputs saved in:
```text
resnet50_augmented_full.pth
```

---

### Observations
- Validation accuracy improved steadily across all 5 epochs without plateauing,
  suggesting further improvement may be possible with more epochs.
- Improvement over exp_03 was marginal (68.17% → 69.35%) despite using over
  3x more data, indicating the model is approaching a performance ceiling
  with the current frozen backbone strategy.
- Training and validation accuracy are close, suggesting the model generalizes
  well without overfitting.
- ModerateDemented class remains the most difficult due to fewer samples (6,464)
  compared to other classes.
- GPU training on vast.ai significantly reduced training time compared to CPU.

---

### Changes from exp_03
- use_subset: False (full dataset, ~40,000 images)
- Class weights reintroduced due to slight class imbalance in full dataset
- Hardware: GPU (vast.ai) instead of CPU

---

### Version Control
- Tag: `exp_04`

---

### Decision
- The marginal improvement from full dataset training suggests the frozen backbone
  is a limiting factor. Next experiment (exp_05) will explore unfreezing deeper
  layers of the backbone (fine-tuning) to allow the model to learn more
  MRI-specific features.
- Will also add precision, recall, F1-score and confusion matrix to evaluation
  from exp_05 onwards.
- Will switch to stratified train/validation split from exp_05 onwards.

---

### Relation to Paper
- [x] Included in paper
- [x] Used for ablation
- [ ] Background only
