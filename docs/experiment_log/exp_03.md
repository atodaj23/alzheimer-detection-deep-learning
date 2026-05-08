## Experiment ID
`exp_03`

### Date
2026-05-04

### Objective
Train a deep learning model on a balanced subset of the AugmentedAlzheimerDataset in order to evaluate the impact of data augmentation compared to the baseline model trained on the OriginalDataset.
This experiment tests whether:
- A larger and more balanced dataset improves model generalization
- Data augmentation provides better feature learning compared to the original dataset
- Balanced class distribution reduces bias toward majority classes
- The training pipeline scales correctly to a larger dataset

---

### Configuration
- Model: ResNet-50 (pretrained)
- Transfer Learning Strategy: frozen feature extractor, train final layer only
- Dataset: AugmentedAlzheimerDataset (Kaggle)
- Subset: 3000 images per class (balanced subset)
- Total Dataset Size: 12,000 images
- Classes:
  - MildDemented
  - ModerateDemented
  - NonDemented
  - VeryMildDemented

- Train / Validation Split: 80% / 20%
- Batch Size: 32
- Epochs: 5
- Optimizer: Adam
- Learning Rate: 0.001
- Loss Function: CrossEntropyLoss (no class weights – balanced subset)
- Random Seed: 42

Config file used:
N/A 

---

### Method
- Load AugmentedAlzheimerDataset using ImageFolder
- Use preprocessing pipeline from exp_01
- Extend preprocessing pipeline to include:
  - train / validation split
  - train_loader
  - val_loader
- Create a balanced subset by selecting 3000 samples per class
- Load pretrained ResNet-50
- Freeze pretrained backbone layers
- Replace final fully connected layer for 4-class classification
- Train model for 5 epochs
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
Summary of quantitative results.

| Metric | Value |
|------|-------|
| Best Validation Accuracy | 68.17% |
| Best Epoch | 5 |
| Training Accuracy at Best Epoch | 70.89% |
| Validation Loss at Best Epoch | 0.7376 |


Raw outputs saved in:
```text
resnet50_augmented_subset.pth
```

---

### Observations
- Validation accuracy shows steady improvement across epochs without early plateau.
- Performance is higher than the baseline model trained on the OriginalDataset.
- Balanced subset improves learning stability and reduces bias toward dominant classes.
- The model benefits from increased data diversity provided by augmentation.
- The performance gain confirms that dataset size and balance significantly impact model generalization.

---

### Changes from exp_02
- Dataset: OriginalDataset → AugmentedAlzheimerDataset
- use_subset: True (3000 images per class, 12,000 total)
- Loss Function: CrossEntropyLoss (no class weights — balanced subset ensures 
  equal class representation)

---

### Decision
- Keep as intermediate experiment for evaluating augmented data behavior
- Use results to justify full augmented dataset training in exp_04
- Proceed to training on full AugmentedAlzheimerDataset
- Later compare exp_02, exp_03, and exp_04 results

---

### Relation to Paper
- [x] Included in paper
- [x] Used for ablation
- [ ] Background only
