## Experiment ID
`exp_09_verify`

### Date
2026-05-15

### Objective
Verify that the results of exp_09 are not dependent on a favorable
random split and that no data leakage exists between validation and
test sets.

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

### Conclusion
Results are consistent across both random seeds, remaining above 98%
test accuracy with zero val/test overlap in both cases. This confirms
that exp_09 results are genuine and not the product of a favorable
split or data leakage.

---

### Version Control
- - Tag: `exp_09_verify`

---

### Relation to Paper
- [ ] Included in paper
- [ ] Used for ablation
- [x] Background only