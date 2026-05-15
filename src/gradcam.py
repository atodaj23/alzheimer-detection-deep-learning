# Config 
MODEL_PATH = "resnet50_exp09_verify_best_acc.pth"
ORIGINAL_DATA_PATH = "data/OriginalDataset"
OUTPUT_DIR = "results/gradcam"
NUM_CLASSES = 4
RANDOM_STATE = 42

import os
import numpy as np
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from sklearn.model_selection import train_test_split
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.cm as cm

os.makedirs(OUTPUT_DIR, exist_ok=True)

def get_eval_transform():
    # deterministic eval transform (same as used in training)
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

def get_display_transform():
    # transform for display only: resize without normalization
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((224, 224)),
    ])

def load_model(model_path, device):
    model = models.resnet50(weights=None)

    # match training dropout + linear classifier
    model.fc = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(model.fc.in_features, NUM_CLASSES)
    )
    model.load_state_dict(torch.load(model_path, weights_only=True, map_location=device))
    model.to(device)
    model.eval()
    print(f"Model loaded from {model_path}")
    return model

class GradCAM:
    # computes class activation maps by weighting feature maps with gradients of the predicted class score

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, input_tensor):
        # generates Grad-CAM heatmap for the predicted class
        self.model.zero_grad()

        output = self.model(input_tensor)
        predicted_class = output.argmax(dim=1).item()

        # confidence score
        probabilities = torch.softmax(output, dim=1)
        confidence = probabilities[0, predicted_class].item()

        # backpropagate gradient for the predicted class
        score = output[0, predicted_class]
        score.backward()

        # global average pooling of gradients
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)

        # weighted sum of activation maps
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)

        # normalize to [0, 1]
        cam = cam.squeeze().cpu().numpy()
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()

        # resize to input size
        cam_pil = Image.fromarray((cam * 255).astype(np.uint8))
        cam_resized = cam_pil.resize((224, 224), Image.BILINEAR)
        heatmap = np.array(cam_resized) / 255.0

        return heatmap, predicted_class, confidence

def overlay_heatmap(original_img, heatmap, alpha=0.5):
    # overlays Grad-CAM heatmap on the original image
    original_np = np.array(original_img.convert("RGB"))
    heatmap_colored = cm.jet(heatmap)[:, :, :3]
    heatmap_colored = (heatmap_colored * 255).astype(np.uint8)
    overlay = (alpha * heatmap_colored + (1 - alpha) * original_np).astype(np.uint8)
    return overlay

def save_gradcam_figure(original_img, heatmap, class_name, predicted_name, confidence, filename):
    # saves a three-panel figure: original MRI , heatmap , overlay.
    overlay = overlay_heatmap(original_img, heatmap)
    original_np = np.array(original_img.convert("RGB"))
    heatmap_colored = cm.jet(heatmap)[:, :, :3]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle(
        f"Grad-CAM — True: {class_name} | Predicted: {predicted_name} ({confidence:.2%})",
        fontsize=13
    )
    axes[0].imshow(original_np)
    axes[0].set_title("Original MRI")
    axes[0].axis("off")

    axes[1].imshow(heatmap_colored)
    axes[1].set_title("Grad-CAM Heatmap")
    axes[1].axis("off")

    axes[2].imshow(overlay)
    axes[2].set_title("Overlay")
    axes[2].axis("off")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # load model
    model = load_model(MODEL_PATH, device)

    # target layer for Grad-CAM: last residual block of ResNet-50
    target_layer = model.layer4[-1]
    gradcam = GradCAM(model, target_layer)

    # load original dataset with eval transform
    eval_transform = get_eval_transform()
    display_transform = get_display_transform()

    full_dataset = datasets.ImageFolder(
        root=ORIGINAL_DATA_PATH,
        transform=eval_transform
    )

    targets = [label for _, label in full_dataset.samples]
    indices = list(range(len(full_dataset)))

    _, test_indices = train_test_split(
        indices,
        test_size=0.5,
        stratify=targets,
        random_state=RANDOM_STATE
    )

    class_names = full_dataset.classes
    print(f"Class names: {class_names}")
    print(f"Test set size: {len(test_indices)} images")

    # find one correctly classified image per class
    found = {}

    for idx in test_indices:
        if len(found) == NUM_CLASSES:
            break

        img_path, true_label = full_dataset.samples[idx]

        if true_label in found:
            continue

        # load preprocessed tensor
        img_tensor, _ = full_dataset[idx]
        img_tensor = img_tensor.unsqueeze(0).to(device)

        # get prediction
        with torch.no_grad():
            output = model(img_tensor)
            pred_label = output.argmax(dim=1).item()

        # only use correctly classified images
        if pred_label == true_label:
            original_pil = Image.open(img_path)
            original_pil = display_transform(original_pil)
            found[true_label] = (img_tensor, original_pil, true_label)
            print(f"Found correct image for class: {class_names[true_label]}")

    if len(found) < NUM_CLASSES:
        print(f"Warning: only found {len(found)}/{NUM_CLASSES} correctly classified images")

    # generate Grad-CAM for each found image
    for true_label, (img_tensor, original_pil, _) in found.items():
        img_tensor = img_tensor.clone().requires_grad_(True)

        # generate heatmap for predicted class
        heatmap, pred_label, confidence = gradcam.generate(img_tensor)

        class_name = class_names[true_label]
        predicted_name = class_names[pred_label]
        filename = f"gradcam_{class_name.lower().replace(' ', '_')}.png"

        save_gradcam_figure(
            original_img=original_pil,
            heatmap=heatmap,
            class_name=class_name,
            predicted_name=predicted_name,
            confidence=confidence,
            filename=filename
        )
    print(f"\nAll Grad-CAM figures saved to {OUTPUT_DIR}/")

if __name__ == "__main__":
    main()