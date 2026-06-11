## Experiment ID
`exp_09_verify`

### Date
2026-05-15

### Objective
Verify that the results of exp_09 are not dependent on a favorable random split and that no data leakage exists between validation and test sets.

---

### Configuration
Identical to exp_09 with one change:
- Random Seed: 123 (was 42 in exp_09)
- Save paths: resnet50_exp09_verify_best_acc.pth,
              resnet50_exp09_verify_best_vmd_recall.pth

---

### Verification Checks
- Val/test overlap: **0** — confirmed no data leakage between sets
- Different random seed produces a completely different val/test split
- Same training setup, same augmentation, same architecture

---

### Results

#### Validation Results

| Metric              | Best Accuracy Model | Best VMD Recall Model |
| ------------------- | ------------------- | --------------------- |
| Epoch               | 19                  | 20                    |
| Validation Accuracy | 98.78%              | 98.34%                |
| VMD Recall (val)    | 0.9804              | 0.9929                |

---

#### Test Set Results

| Metric                     | Best Accuracy Model | Best VMD Recall Model |
| -------------------------- | ------------------- | --------------------- |
| Epoch                      | 19                  | 20                    |
| Test Loss                  | 0.0506              | 0.0469                |
| Test Accuracy              | 98.25%              | 98.06%                |
| VeryMildDemented Recall    | 0.9652              | 0.9830                |
| VeryMildDemented Precision | 0.99                | 0.96                  |
| VeryMildDemented F1-score  | 0.98                | 0.97                  |
| Macro F1-score             | 0.99                | 0.99                  |

---

#### Per-class Results — Best Accuracy Model (test set)

| Class            | Precision | Recall | F1-score | Support |
| ---------------- | --------- | ------ | -------- | ------- |
| MildDemented     | 0.99      | 1.00   | 0.99     | 448     |
| ModerateDemented | 1.00      | 1.00   | 1.00     | 32      |
| NonDemented      | 0.98      | 0.99   | 0.98     | 1,600   |
| VeryMildDemented | 0.99      | 0.97   | 0.98     | 1,120   |
| Macro avg        | 0.99      | 0.99   | 0.99     | 3,200   |
| Weighted avg     | 0.98      | 0.98   | 0.98     | 3,200   |

---

#### Confusion Matrix — Best Accuracy Model (test set)

| Actual \ Predicted | MildDemented | ModerateDemented | NonDemented | VeryMildDemented |
| ------------------ | ------------ | ---------------- | ----------- | ---------------- |
| MildDemented       | 446          | 0                | 0           | 2                |
| ModerateDemented   | 0            | 32               | 0           | 0                |
| NonDemented        | 1            | 0                | 1,585       | 14               |
| VeryMildDemented   | 2            | 0                | 37          | 1,081            |

---

#### Per-class Results — Best VMD Recall Model (test set)

| Class            | Precision | Recall | F1-score | Support |
| ---------------- | --------- | ------ | -------- | ------- |
| MildDemented     | 0.99      | 0.98   | 0.99     | 448     |
| ModerateDemented | 1.00      | 1.00   | 1.00     | 32      |
| NonDemented      | 0.99      | 0.98   | 0.98     | 1,600   |
| VeryMildDemented | 0.96      | 0.98   | 0.97     | 1,120   |
| Macro avg        | 0.99      | 0.99   | 0.99     | 3,200   |
| Weighted avg     | 0.98      | 0.98   | 0.98     | 3,200   |

---

#### Confusion Matrix — Best VMD Recall Model (test set)

| Actual \ Predicted | MildDemented | ModerateDemented | NonDemented | VeryMildDemented |
| ------------------ | ------------ | ---------------- | ----------- | ---------------- |
| MildDemented       | 441          | 0                | 1           | 6                |
| ModerateDemented   | 0            | 32               | 0           | 0                |
| NonDemented        | 1            | 0                | 1,564       | 35               |
| VeryMildDemented   | 5            | 0                | 14          | 1,101            |

---

#### Raw Outputs Saved

```
resnet50_exp09_verify_best_acc.pth
resnet50_exp09_verify_best_vmd_recall.pth
```
---

### Observations
- Minor differences between the two exp_09 runs are expected due to different train/validation/test splits and stochastic training behavior.
- Although accuracy decreased slightly from 98.69% to 98.06%, the overall performance trend remained consistent across both runs.
- Results are consistent across both random seeds, remaining above 98% test accuracy with zero val/test overlap in both cases. This strongly suggests that exp_09 results are robust and not caused by favorable data splitting or leakage.
- The results will be used as final for the thesis, on figures and Grad-CAM visualizations.

---

### Version Control
- Tag: `exp_09_verify`

---

### Relation to Paper
- [x] Included in paper
- [x] Used for ablation
- [ ] Background only
