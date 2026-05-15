## Experiment ID
`exp_09`

### Date
2026-05-15

### Objective
Evaluate whether applying medically reasonable training-only augmentation on top of the pre-augmented dataset improves generalization to unseen original MRI images. All other configuration parameters are kept identical to exp_07 to isolate the effect of the additional augmentation transforms.

This experiment tests whether:
- RandomHorizontalFlip, RandomRotation, and RandomAffine applied during training reduce overfitting to the synthetic patterns of the augmented dataset
- The model learns more invariant features that transfer better to the original dataset distribution
- Test accuracy and VeryMildDemented recall on unseen original data improve compared to exp_07.

---

### Configuration
- Model: ResNet-50 (pretrained)
- Transfer Learning Strategy: layer3 and layer4 unfrozen, remaining layers frozen
- Training Dataset: AugmentedAlzheimerDataset (full, 33,984 images)
- Training Transform: augmented (RandomHorizontalFlip, RandomRotation, RandomAffine)
- Validation Dataset: OriginalDataset (50% stratified split, 3,200 images)
- Validation Transform: deterministic (eval only, no augmentation)
- Test Dataset: OriginalDataset (50% stratified split, 3,200 images)
- Test Transform: deterministic (eval only, no augmentation)
- Batch Size: 32
- Epochs: 20
- Optimizer: Adam (differential learning rates + weight decay)
  - layer3: lr = 1e-5
  - layer4: lr = 1e-5
  - fc (classifier): lr = 1e-3
  - weight_decay: 1e-4
- Loss Function: CrossEntropyLoss with class weights
- VeryMildDemented weight boosted by 1.25x → final weight: 1.1853
- Dropout: 0.4 before final linear layer
- Random Seed: 42
- Hardware: GPU (vast.ai rented instance, CUDA)

Config file used:
N/A

---

### Training Augmentation Applied
- transforms.RandomHorizontalFlip(p=0.5)
- transforms.RandomRotation(degrees=5)
- transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05))

These transforms are medically reasonable for MRI data:
- HorizontalFlip: brain hemispheres are roughly symmetric
- RandomRotation (5°): simulates small scan positioning variation
- RandomAffine: simulates minor patient movement during acquisition

Note: these transforms are applied on top of the pre-augmented Kaggle dataset. This means the model sees randomly varied versions of already augmented images each epoch, increasing effective training diversity.

---

### Method
- Load full AugmentedAlzheimerDataset with training augmentation transform
- Load OriginalDataset with eval transform for both val and test sets
- Verify zero overlap between val and test indices
- Compute class weights from augmented dataset distribution
- Apply 1.25x boost to VeryMildDemented class weight
- Load pretrained ResNet-50 with dropout (0.4) before fc layer
- Freeze all backbone layers except layer3 and layer4
- Apply differential learning rates with weight decay
- Train model for 20 epochs on GPU
- Track VeryMildDemented recall every epoch on validation set
- Save best model by overall validation accuracy → resnet50_exp09_best_acc.pth
- Save best model by VeryMildDemented recall → resnet50_exp09_best_vmd_recall.pth
- After training: evaluate both checkpoints once on test set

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
| Epoch | 19 | 16 |
| Validation Accuracy | 98.81% | 97.66% |
| VMD Recall (val) | — | 0.9920 |

#### Test Set Results 

| Metric | Best Accuracy Model | Best VMD Recall Model |
|--------|--------------------|-----------------------|
| Epoch | 19 | 16 |
| Test Accuracy | 98.69% | — |
| VeryMildDemented Recall | 0.9857 | — |
| VeryMildDemented Precision | 0.98 | — |
| VeryMildDemented F1-score | 0.98 | — |

#### Per-class Results — Best Accuracy Model (test set)

| Class | Precision | Recall | F1-score | Support |
|-------|-----------|--------|----------|---------|
| MildDemented | 0.99 | 1.00 | 1.00 | 448 |
| ModerateDemented | 1.00 | 1.00 | 1.00 | 32 |
| NonDemented | 0.99 | 0.98 | 0.99 | 1,600 |
| VeryMildDemented | 0.98 | 0.99 | 0.98 | 1,120 |
| Macro avg | 0.99 | 0.99 | 0.99 | 3,200 |

#### Confusion Matrix — Best Accuracy Model (test set)

| | MildDemented | ModerateDemented | NonDemented | VeryMildDemented |
|--|--|--|--|--|
| MildDemented | 448 | 0 | 0 | 0 |
| ModerateDemented | 0 | 32 | 0 | 0 |
| NonDemented | 3 | 0 | 1,574 | 23 |
| VeryMildDemented | 1 | 0 | 15 | 1,104 |

Raw outputs saved in:
```text
resnet50_exp09_best_acc.pth
resnet50_exp09_best_vmd_recall.pth
```

---

### Observations
- Training augmentation produced a significant improvement over exp_07.
- The improvement is explained by the domain gap between the augmented training dataset and the original test dataset. Without additional augmentation, the model learned the specific synthetic patterns of the Kaggle dataset. Adding random transforms encouraged the model to learn more invariant features that generalize better to original MRI images.
- MildDemented achieved near-perfect classification (448/448) in the best accuracy model - all cases correctly identified.
- ModerateDemented also achieved near-perfect classification in both checkpoints.
- The main remaining confusion is between NonDemented and VeryMildDemented, consistent with all previous experiments and with clinical difficulty at this boundary.
- Training accuracy (97-99%) and test accuracy (98.69%) are very close, indicating good generalization with minimal overfitting.
- Because the Kaggle training dataset is already pre-augmented, it is difficult to isolate how much improvement comes from the additional online augmentation alone.

---

### Changes from exp_07
- Training transform: added RandomHorizontalFlip, RandomRotation, RandomAffine
- Validation/test transforms: unchanged — deterministic eval transform only
- preprocessing.py: split into get_train_transform() and get_eval_transform()
---

### Version Control
- Tag: `exp_09`

---

### Decision
- The best accuracy model (test acc 98.69%, VMD recall 0.9857) is the strongest overall result in this thesis.
- Perform a verification run for this experiment to confirm that the results are not caused by data leakage or a favorable train/test split.

---

### Relation to Paper
- [x] Included in paper
- [x] Used for ablation
- [ ] Background only
