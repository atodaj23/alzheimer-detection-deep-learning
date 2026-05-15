# System Design

## 1. System Architecture

The system is a deep learning pipeline for Alzheimer's disease classification from MRI brain scans. It consists of four components:

- **Preprocessing** (`src/preprocessing.py`) — loads, transforms, and splits the data
- **Model** (`src/model.py`) — defines the ResNet-50 architecture
- **Training** (`src/train.py`) — runs the training loop and evaluation
- **Visualization** (`src/gradcam.py`, `src/generate_figures.py`) — generates Grad-CAM heatmaps and result figures

---

## 2. Data Handling and Structure

The system uses two datasets organized in class-based folders:
```
data/
├── AugmentedAlzheimerDataset/  
│   ├── MildDemented/
│   ├── ModerateDemented/
│   ├── NonDemented/
│   └── VeryMildDemented/
└── OriginalDataset/             
    ├── MildDemented/
    ├── ModerateDemented/
    ├── NonDemented/
    └── VeryMildDemented/
```

Training uses the AugmentedAlzheimerDataset. Validation and test sets are drawn from the OriginalDataset using a stratified 50/50 split (random_state=123), ensuring that only original MRI images are used during evaluation.

Two transform pipelines are applied:
- **Training transform:** Grayscale → Resize (224×224) → RandomHorizontalFlip → RandomRotation → RandomAffine → ToTensor → Normalize
- **Eval transform:** Grayscale → Resize (224×224) → ToTensor → Normalize

---

## 3. Model Architecture

ResNet-50 pretrained on ImageNet is used as the backbone. All layers are frozen except layer3 and layer4, which are fine-tuned at a low learning rate (1e-5) to adapt to MRI-specific features. The original classifier is replaced with:
Dropout(0.4) → Linear(2048 → 4)

---

## 4. Training Design

- **Optimizer:** Adam with differential learning rates (layer3/layer4: 1e-5, fc: 1e-3) and weight decay 1e-4
- **Loss:** CrossEntropyLoss with class weights, VeryMildDemented boosted by 1.25x
- **Checkpoints:** Two models saved — best validation accuracy and best VeryMildDemented recall
- **Test evaluation:** Performed once after training on the held-out test set

---

## 5. Technologies Used

| Technology | Purpose |
|------------|---------|
| Python 3.x | Primary language |
| PyTorch ≥2.0.0 | Deep learning framework |
| torchvision ≥0.15.0 | Pretrained models and transforms |
| scikit-learn ≥1.3.0 | Data splitting and metrics |
| matplotlib ≥3.7.0 | Figures and visualizations |
| numpy ≥1.24.0 | Array operations and data manipulation |
| Pillow ≥10.0.0 | Image loading and processing |
| pytest ≥9.0.0 | Unit testing |
| Git | Version control and experiment tagging |
