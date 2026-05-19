[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/9-qu61Cd)
[![Open in Visual Studio Code](https://classroom.github.com/assets/open-in-vscode-2e0aaae1b6195c2367325f4f02e2d04e9abb55f0b24a779b69b11b9e10269abc.svg)](https://classroom.github.com/online_ide?assignment_repo_id=23518937&assignment_repo_type=AssignmentRepo)

# Early Alzheimer’s Disease Detection from MRI Scans Using Deep Learning
**Student:** Anxhela Todaj  
**Bachelor Thesis Project**  
**Department of Computer Engineering**  
**Epoka University**


This project focuses on the early detection of Alzheimer’s disease using MRI brain scans and deep learning techniques.  
A transfer learning approach is used, where a pretrained ResNet-50 convolutional neural network is fine-tuned to classify MRI scans into four cognitive stages: Non Demented, Very Mild Demented, Mild Demented, and Moderate Demented.

The project places particular emphasis on improving recall for the Very Mild Demented class, as early-stage detection is the most clinically critical objective.

---

## Research Objective

- Develop a deep learning model for Alzheimer’s classification using MRI scans  
- Apply transfer learning with a pretrained ResNet-50 architecture
- Preprocess MRI data (grayscale conversion, resizing, normalization, augmentation)  
- Evaluate model performance using accuracy, precision, recall, F1-score, and confusion matrix
- Prioritize VeryMildDemented recall as the primary clinical metric 
- Improve interpretability using Grad-CAM visualizations  

**Research Question:**  
Can transfer learning models accurately detect early-stage Alzheimer’s disease from MRI scans?

**Hypothesis:**  
A pretrained ResNet-50 model fine-tuned on MRI data with progressive fine-tuning and clinically motivated loss weighting may achieve reliable classification performance for Alzheimer's disease detection, with particular emphasis on early-stage recall.

---

## Project Plan
### Timeline
| Date | Task | Output |
|------|------|--------|
| April 13–19 | Problem definition, dataset research, proposal writing | `docs/proposal.md` |
| April 20–26 | Requirements analysis, dataset selection, preprocessing pipeline (exp_01) | `docs/requirements.md`, `src/`, `docs/experiment_log/` |
| April 27 – May 03 | Baseline training on original dataset (exp_02) | `src/`, `docs/experiment_log/` |
| May 04 – May 10 | augmented dataset training, fine-tuning layer4 (exp_03-exp_05) | `src/`, `docs/experiment_log/`, `requirements.txt` |
| May 11 – May 17 | Deep fine-tuning, clean evaluation, training augmentation (exp_06-exp_09), figures, Grad-CAM, system design | `src/`, `docs/experiment_log/`, `results/`, `docs/design.md` |
| May 18 – May 25 | Final report writing, presentation | `docs/final-report.md`, `presentation/` |

---

## Experiments

Each experiment is:
- Reproducible with a fixed random seed
- Logged in `docs/experiment_log/`
- Version-controlled with a Git tag

| ID | Description |
|----|-------------|
| exp_01 | Preprocessing validation |
| exp_02 | Baseline transfer learning on OriginalDataset |
| exp_03 | Training on balanced subset of AugmentedDataset |
| exp_04 | Training on full AugmentedDataset |
| exp_05 | Fine-tuning layer4 |
| exp_06 | Deep fine-tuning layer3+layer4 |
| exp_07 | Clean evaluation - train on augmented, val/test on original |
| exp_08 | Scheduler (ReduceLROnPlateau) and early stopping |
| exp_09 | Training-only augmentation with test set evaluation |
| exp_09_verify | Verification run (seed=123) of exp_09 final model: 98.25% test accuracy |

---

## Running the Code
Install dependencies:

```
pip install -r requirements.txt
```

Train the model:
```
python src/train.py
```

Generate figures:
```
python src/generate_figures.py
```

Generate Grad-CAM visualizations:
```
python src/gradcam.py
```

Run tests:
```
python -m pytest tests/test_preprocessing.py
```
---

## Results

Results are stored in:
- `results/figures/` — training curves, confusion matrices, summary chart
- `results/gradcam/` — Grad-CAM heatmaps for all four classes

Best result (exp_09_verify):
- Test Accuracy: **98.25%**
- VeryMildDemented Recall: **96.52%**

---
## Status

* [x] Baseline completed
* [x] Experiments completed
* [x] Paper draft started

## Repository Framework

```
graduation-project/
│
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
│
├── docs/
│   ├── Readme.md
│   ├── proposal.md
│   ├── requirements.md
│   ├── design.md
│   ├── weekly-reports/
│   │   ├── week01.md
│   │   ├── week02.md
│   │   └── ...
│   ├── experiment_log/
│   │   ├── experiment_log.md
│   │   ├── exp_01.md
│   │   └── ...
│   └── final-report.md
│
├── results/
│   ├── figures/
│   ├── gradcam/
│
├── src/
│   ├── preprocessing.py
│   ├── model.py
│   ├── train.py
│   ├── generate_figures.py
│   └── gradcam.py
│
├── tests/
│   └── test_preprocessing.py
│
├── presentation/
│   └── final-presentation.pptx
│
└── .github/
    └──  ISSUE_TEMPLATE/

```
