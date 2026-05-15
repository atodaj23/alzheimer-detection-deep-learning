# Config 
MODEL_PATH = "resnet50_exp09_verify_best_acc.pth"
ORIGINAL_DATA_PATH = "data/OriginalDataset"
OUTPUT_DIR = "results/gradcam"
NUM_CLASSES = 4
RANDOM_STATE = 123

import os
import numpy as np
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from sklearn.model_selection import train_test_split
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.cm as cm

os.makedirs(OUTPUT_DIR, exist_ok=True)

def get_eval_transform():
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
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((224, 224)),
    ])

def load_model(model_path, device):
    model = models.resnet50(weights=None)
    model.fc = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(model.fc.in_features, NUM_CLASSES)
    )
    model.load_state_dict(torch.load(model_path, weights_only=True, map_location=device))
    model.to(device)
    model.eval()
    return model

def save_figure(original_img, heatmap_only, cam_image, class_name,
                predicted_name, confidence, filename):
    original_np = np.array(original_img.convert("RGB"))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle(
        f"Grad-CAM — True: {class_name} | Predicted: {predicted_name} ({confidence:.2%})",
        fontsize=13
    )

    axes[0].imshow(original_np)
    axes[0].set_title("Original MRI")
    axes[0].axis("off")

    axes[1].imshow(heatmap_only)
    axes[1].set_title("Grad-CAM Heatmap")
    axes[1].axis("off")

    axes[2].imshow(cam_image)
    axes[2].set_title("Overlay")
    axes[2].axis("off")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = load_model(MODEL_PATH, device)

    # target layer for Grad-CAM: last residual block of ResNet-50
    target_layer = [model.layer4[-1]]

    full_dataset = datasets.ImageFolder(
        root=ORIGINAL_DATA_PATH,
        transform=get_eval_transform()
    )

    # Use same test split as exp_09_verify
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

    # one correctly classified test image from each class is selected
    found = {}

    for idx in test_indices:
        if len(found) == NUM_CLASSES:
            break

        img_path, true_label = full_dataset.samples[idx]

        if true_label in found:
            continue

        img_tensor, _ = full_dataset[idx]
        img_tensor_batch = img_tensor.unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(img_tensor_batch)
            pred_label = output.argmax(dim=1).item()

        if pred_label == true_label:
            original_pil = get_display_transform()(Image.open(img_path))
            found[true_label] = (img_tensor_batch, original_pil, true_label)
            print(f"Found correct image for class: {class_names[true_label]}")

    if len(found) < NUM_CLASSES:
        print(f"Warning: only found {len(found)}/{NUM_CLASSES} correctly classified images")

    # generate Grad-CAM for each found image
    with GradCAM(model=model, target_layers=target_layer) as cam:
        for true_label, (img_tensor_batch, original_pil, _) in found.items():

            # generate Grad-CAM heatmap for predicted class
            grayscale_cam = cam(input_tensor=img_tensor_batch, targets=None)
            grayscale_cam = grayscale_cam[0]

            # get confidence score
            with torch.no_grad():
                output = model(img_tensor_batch)
                probabilities = torch.softmax(output, dim=1)
                pred_label = output.argmax(dim=1).item()
                confidence = probabilities[0, pred_label].item()

            original_np = np.array(original_pil.convert("RGB")) / 255.0

            # heatmap panel
            heatmap_only = cm.jet(grayscale_cam)[:, :, :3]

            # overlay: heatmap blended on original MRI
            cam_image = show_cam_on_image(original_np, grayscale_cam, use_rgb=True)

            class_name = class_names[true_label]
            predicted_name = class_names[pred_label]
            filename = f"gradcam_{class_name.lower().replace(' ', '_')}.png"

            save_figure(
                original_img=original_pil,
                heatmap_only=heatmap_only,
                cam_image=cam_image,
                class_name=class_name,
                predicted_name=predicted_name,
                confidence=confidence,
                filename=filename
            )

    print(f"\nAll Grad-CAM figures saved to {OUTPUT_DIR}/")

if __name__ == "__main__":
    main()