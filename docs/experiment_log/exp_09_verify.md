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

| Metric | exp_09 (seed=42) | exp_09_verify (seed=123) |
|--------|-----------------|--------------------------|
| Val/test overlap | 0 | 0 |
| Best test accuracy | 98.69% | 98.25% |
| VMD Recall (acc model) | 0.9857 | 0.9652 |
| VMD Recall (recall model) | 0.9920 | 0.9830 |

---

### Observations
- Minor differences between the two exp_09 runs are expected due to different train/validation/test splits and stochastic training behavior.
- Although accuracy decreased slightly from 98.69% to 98.25%, the overall performance trend remained consistent across both runs.
- Results are consistent across both random seeds, remaining above 98% test accuracy with zero val/test overlap in both cases. This strongly suggests that exp_09 results are robust and not caused by favorable data splitting or leakage.
- The results will be used as final for the thesis, on figures and Grad-CAM visualizations.

---

### Version Control
- Tag: `exp_09_verify`

---

### Relation to Paper
- [x] Included in paper
- [x] Used for ablation
- [x] Background only
