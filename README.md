[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/9-qu61Cd)
[![Open in Visual Studio Code](https://classroom.github.com/assets/open-in-vscode-2e0aaae1b6195c2367325f4f02e2d04e9abb55f0b24a779b69b11b9e10269abc.svg)](https://classroom.github.com/online_ide?assignment_repo_id=23518937&assignment_repo_type=AssignmentRepo)

# Early Alzheimer’s Disease Detection from MRI Scans Using Deep Learning
Student: Anxhela Todaj


This project focuses on the early detection of Alzheimer’s disease using MRI brain scans and deep learning techniques.  
A transfer learning approach will be used, where pretrained convolutional neural networks (such as ResNet or EfficientNet) are fine-tuned to classify MRI scans into different cognitive stages (Cognitively Normal, Mild Cognitive Impairment, and Alzheimer’s Disease).

The goal of this project is to develop an automated, reliable, and interpretable system that can support early diagnosis of Alzheimer’s disease.

---

## Research Objective

- Develop a deep learning model for Alzheimer’s classification using MRI scans  
- Apply transfer learning with pretrained CNN architectures  
- Preprocess MRI data (normalization, resizing, slice extraction)  
- Evaluate model performance using standard classification metrics  
- Improve interpretability using Grad-CAM visualizations  

**Research Question:**  
Can transfer learning models accurately detect early-stage Alzheimer’s disease from MRI scans?

**Hypothesis:**  
A pretrained deep learning model fine-tuned on MRI data can achieve reliable classification performance for Alzheimer’s disease detection, even with limited medical imaging data.

---

## Project Plan
### Timeline
| Date | Task | Output |
|------|------|--------|
| April 13–17 | Problem definition, dataset research, proposal writing | `docs/proposal.md` |
| April 20–24 | Requirements analysis, dataset selection | `docs/requirements.md` |
| April 27 – May 01 | System design, model architecture planning | `docs/design.md` |
| May 04 – May 15 | Model implementation (transfer learning) | Code in `src/` |
| May 18 – May 22 | Experiments, evaluation, tuning | `docs/experiment_log.md` |
| May 25 – May 29 | Final report writing, results visualization | `docs/final-report.md` |
| June 01 – June 05 | Model improvements, additional experiments | Final experiment logs |
| June 08 – June 12 | Final report polishing, formatting | Finalized report |
| June 13 – June 15 | Presentation preparation & final submission | Presentation & submission |
---

## Experiments

Each experiment must be:
- Reproducible
- Config-driven
- Logged in `docs/experiment_log.md`

Example:
- exp_01: baseline transfer learning model  
- exp_02: fine-tuned model with augmentation  

---

## Running the Code
Install dependencies.


```bash
pip install -r requirements.txt
python src/experiments/exp_01_baseline.py
````

Or via Docker.

---

## Results

Results are stored in:

* `results/tables`
* `results/figures`

Only final results appear in the paper.

---

## Status

* [ ] Baseline completed
* [ ] Experiments completed
* [ ] Paper draft started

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
    ├── ISSUE_TEMPLATE/
        ├── weekly-report.md
        └── bug-report.md

```
