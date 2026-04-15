# Early Alzheimer’s Disease Detection from MRI Scans Using Deep Learning

**Epoka University**

**Student:** Anxhela Todaj  
**Department:** Computer Engineering  
**Academic Year:** 2025–2026  

---

## 1. Introduction

Alzheimer’s disease (AD) is a progressive neurodegenerative disorder and the leading cause of dementia worldwide. Early detection is critical, as interventions applied in the early stages can slow disease progression and improve patient outcomes.

Magnetic Resonance Imaging (MRI) is a widely used, non-invasive technique for identifying structural brain changes such as hippocampal atrophy and cortical thinning. However, manual analysis of MRI scans is time-consuming and depends heavily on expert interpretation.

Recent advances in deep learning, particularly Convolutional Neural Networks (CNNs), have shown strong performance in medical image analysis. These methods enable automated detection of patterns in MRI scans and can support early diagnosis of Alzheimer’s disease.

---

## 2. Problem Statement

Despite progress in neuroimaging and artificial intelligence, several challenges remain:

- Alzheimer’s is often diagnosed at late stages, limiting treatment effectiveness  
- Manual MRI analysis is subjective and varies between experts  
- Available MRI datasets are limited and may be imbalanced  
- Deep learning models often lack interpretability  
- Models may not generalize well across datasets  

This project aims to develop a deep learning model capable of classifying MRI scans into multiple stages of Alzheimer’s disease, with a focus on early detection.

---

## 3. Research Objectives

- Develop a deep learning model to classify MRI scans into Alzheimer’s stages (CN, MCI, AD)  
- Fine-tune a pretrained model (e.g., ResNet or EfficientNet) for classification  
- Apply preprocessing and data augmentation techniques  
- Evaluate model performance using standard metrics  
- Provide interpretability using Grad-CAM visualizations  

---

## 4. Research Question & Hypothesis

**Research Question:**  
Can deep learning models accurately detect early-stage Alzheimer’s disease from MRI scans?

**Hypothesis:**  
A transfer learning approach using pretrained convolutional neural networks can achieve reliable and accurate classification of Alzheimer’s stages from MRI images, even with limited training data.

---

## 5. Methodology

### 5.1 Dataset

The dataset for this project will consist of MRI brain scans labeled according to cognitive condition (e.g., CN, MCI, AD).

Possible data sources include:
- Alzheimer’s Disease Neuroimaging Initiative (subject to access approval)  
- MRI data provided by a hospital or academic institution (if available)  

---

### 5.2 Data Preprocessing

- Image resizing and normalization  
- Extraction of 2D slices from 3D MRI scans  
- Data augmentation (rotation, flipping, zoom) to improve generalization  

---

### 5.3 Model Development

This project will implement a transfer learning approach using a pretrained convolutional neural network:

- A pretrained model (e.g., ResNet or EfficientNet), originally trained on large-scale image datasets, will be used as the base model  
- The final classification layer will be modified to match the Alzheimer’s classification task (CN, MCI, AD)  
- The model will be fine-tuned on the selected MRI dataset  

---

### 5.4 Evaluation Metrics

- Accuracy  
- Precision, Recall, F1-score  
- Confusion matrix  

---

### 5.5 Experimentation

Each experiment will be:

- Logged in `docs/experiment_log.md`  
- Reproducible  
- Compared against previous results  

---

## 6. Scope

### In Scope

- Classification of Alzheimer’s disease using MRI scans  
- Use of transfer learning with pretrained deep learning models  
- Preprocessing of MRI images (resizing, normalization, slicing)  
- Training and evaluation on publicly available or institution-provided datasets  
- Performance evaluation using standard classification metrics  
- Visualization of model decisions using Grad-CAM  

---

### Out of Scope

- Development of models from scratch (training CNNs from zero)  
- Clinical deployment in real hospital systems  
- Real-time diagnosis systems  
- Multimodal learning (e.g., combining MRI with genetic or clinical data)  
- Medical decision-making or treatment recommendations  

---

## 7. Expected Outcomes

- A functional deep learning model capable of classifying MRI scans into Alzheimer’s stages  
- Achievable classification performance evaluated using standard metrics such as accuracy, precision, recall, and F1-score  
- Visual interpretability of model predictions using Grad-CAM heatmaps to highlight important brain regions  
- A reproducible and well-documented project hosted on GitHub, including code, experiment logs, and reports  

---

## 8. Project Timeline (14 Weeks)

| Week | Task | Deliverable |
|------|------|------------|
| Week 1–2 | Problem definition, dataset research, proposal writing | Proposal (`proposal.md`) |
| Week 3–4 | Requirements analysis, dataset selection | `requirements.md` |
| Week 5–7 | System design, model architecture planning | `design.md` |
| Week 8–10 | Model implementation (transfer learning) | Prototype (code in `src/`) |
| Week 11–12 | Experiments, evaluation, tuning | Experiment logs |
| Week 13–14 | Final report writing, results visualization | `final-report.md` |

---

## 9. Tools & Technologies

- Python  
- PyTorch / TensorFlow  
- NumPy, Pandas  
- Matplotlib / Seaborn  
- Git & GitHub  

---

## 10. Repository Plan

The project will follow a structured GitHub workflow:

- Documentation in `docs/`  
- Code in `src/`  
- Weekly reports in `docs/weekly-reports/`  
- Experiments logged in `docs/experiment_log.md`  

---

## 11. References

[1] Hosseini-Asl, E., Ghazvineh, R., & El-Baz, A. (2018). Alzheimer’s disease diagnostics by a 3D deeply supervised adaptable convolutional network. Frontiers in Bioscience.

[2] Petersen, R. C. (2016). Mild cognitive impairment. Continuum (Minneapolis, Minn.).
