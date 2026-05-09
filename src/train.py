# --- Config ---
DATA_PATH = "data/AugmentedAlzheimerDataset"
NUM_EPOCHS = 20
LEARNING_RATE = 0.00005   # lower lr for layer3 and layer4 to preserve pretrained features
BATCH_SIZE = 32
SAVE_PATH_ACC = "resnet50_exp06_best_acc.pth"
SAVE_PATH_RECALL = "resnet50_exp06_best_vmd_recall.pth"
USE_SUBSET = False
DEEP_FINE_TUNE = True

# VeryMildDemented class index 
VMD_CLASS_INDEX = 3

import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report, confusion_matrix

from preprocessing import get_dataloaders
from model import get_model


def calculate_class_weights(dataset, device):
    targets = [label for _, label in dataset.samples]
    class_counts = torch.bincount(torch.tensor(targets))

    total_samples = len(targets)
    num_classes = len(class_counts)

    class_weights = total_samples / (num_classes * class_counts.float())

    # Conservative boost for VeryMildDemented (index 3) to improve recall
    # for the most clinically critical early-stage class.
    class_weights[VMD_CLASS_INDEX] *= 1.25

    class_weights = class_weights.to(device)
    return class_weights, class_counts


def compute_vmd_recall(all_labels, all_preds, vmd_index):
    true_positives = sum(
        1 for true, pred in zip(all_labels, all_preds)
        if true == vmd_index and pred == vmd_index
    )
    actual_positives = sum(1 for true in all_labels if true == vmd_index)

    if actual_positives == 0:
        return 0.0

    return true_positives / actual_positives

def train_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    train_loader, val_loader, full_dataset = get_dataloaders(
        path=DATA_PATH,
        batch_size=BATCH_SIZE,
        train_split=0.8,
        use_subset=USE_SUBSET
    )

    print("Class order:", full_dataset.class_to_idx)

    class_weights, class_counts = calculate_class_weights(full_dataset, device)
    print("Full dataset class counts:", class_counts.tolist())
    print("Class weights (with VeryMildDemented boosted):", class_weights.tolist())

    model = get_model(num_classes=4, deep_fine_tune=DEEP_FINE_TUNE)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Differential learning rates:
    # layer3 and layer4 use very low lr to gently fine-tune pretrained weights
    # fc uses higher lr as it is randomly initialized and needs to learn faster
    optimizer = optim.Adam([
        {"params": model.layer3.parameters(), "lr": LEARNING_RATE},
        {"params": model.layer4.parameters(), "lr": LEARNING_RATE},
        {"params": model.fc.parameters(), "lr": 0.001}
    ])

    best_val_acc = 0.0
    best_vmd_recall = 0.0
    best_acc_epoch = 0
    best_recall_epoch = 0

    for epoch in range(NUM_EPOCHS):
        model.train()

        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

        train_epoch_loss = train_loss / len(train_loader)
        train_accuracy = 100 * train_correct / train_total

        model.eval()

        val_loss = 0.0
        val_correct = 0
        val_total = 0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        val_epoch_loss = val_loss / len(val_loader)
        val_accuracy = 100 * val_correct / val_total
        vmd_recall = compute_vmd_recall(all_labels, all_preds, VMD_CLASS_INDEX)

        print(
            f"Epoch [{epoch + 1}/{NUM_EPOCHS}] "
            f"Train Loss: {train_epoch_loss:.4f} "
            f"Train Acc: {train_accuracy:.2f}% "
            f"Val Loss: {val_epoch_loss:.4f} "
            f"Val Acc: {val_accuracy:.2f}% "
            f"VMD Recall: {vmd_recall:.4f}"
        )

        # Save best model by overall validation accuracy
        if val_accuracy > best_val_acc:
            best_val_acc = val_accuracy
            best_acc_epoch = epoch + 1
            torch.save(model.state_dict(), SAVE_PATH_ACC)
            print(f"  -> Best accuracy model saved at epoch {best_acc_epoch} ({best_val_acc:.2f}%)")

        # Save best model by VeryMildDemented recall
        if vmd_recall > best_vmd_recall:
            best_vmd_recall = vmd_recall
            best_recall_epoch = epoch + 1
            torch.save(model.state_dict(), SAVE_PATH_RECALL)
            print(f"  -> Best VMD recall model saved at epoch {best_recall_epoch} ({best_vmd_recall:.4f})")

    print(f"\nTraining completed.")
    print(f"Best validation accuracy: {best_val_acc:.2f}% at epoch {best_acc_epoch}")
    print(f"Best VeryMildDemented recall: {best_vmd_recall:.4f} at epoch {best_recall_epoch}")

    print("\nClassification Report (last epoch):")
    print(classification_report(
        all_labels,
        all_preds,
        target_names=full_dataset.classes
    ))

    print("Confusion Matrix (last epoch):")
    print(confusion_matrix(all_labels, all_preds))

if __name__ == "__main__":
    train_model()