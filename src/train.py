import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report, confusion_matrix

from preprocessing import get_dataloaders
from model import get_model

# --- Config ---
DATA_PATH = "data/AugmentedAlzheimerDataset"
NUM_EPOCHS = 10
LEARNING_RATE = 0.0001
BATCH_SIZE = 32
SAVE_PATH = "resnet50_exp05.pth"
USE_SUBSET = False
FINE_TUNE = True

def calculate_class_weights(dataset, device):
    targets = [label for _, label in dataset.samples]
    class_counts = torch.bincount(torch.tensor(targets))

    total_samples = len(targets)
    num_classes = len(class_counts)

    class_weights = total_samples / (num_classes * class_counts.float())
    class_weights = class_weights.to(device)

    return class_weights, class_counts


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
    print("Class weights:", class_weights.tolist())

    model = get_model(num_classes=4, fine_tune=FINE_TUNE)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Differential learning rates:
    # layer4 uses lower lr to gently fine-tune pretrained weights
    # fc uses higher lr as it is randomly initialized and needs to learn faster
    optimizer = optim.Adam([
        {"params": model.layer4.parameters(), "lr": LEARNING_RATE},
        {"params": model.fc.parameters(), "lr": 0.001}
    ])

    best_val_acc = 0.0
    best_epoch = 0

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

        print(
            f"Epoch [{epoch + 1}/{NUM_EPOCHS}] "
            f"Train Loss: {train_epoch_loss:.4f} "
            f"Train Acc: {train_accuracy:.2f}% "
            f"Val Loss: {val_epoch_loss:.4f} "
            f"Val Acc: {val_accuracy:.2f}%"
        )

        if val_accuracy > best_val_acc:
            best_val_acc = val_accuracy
            best_epoch = epoch + 1
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"Best model saved at epoch {best_epoch}")

    print(f"\nTraining completed. Best validation accuracy: {best_val_acc:.2f}% at epoch {best_epoch}")

    print("\nClassification Report:")
    print(classification_report(
        all_labels,
        all_preds,
        target_names=full_dataset.classes
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(all_labels, all_preds))


if __name__ == "__main__":
    train_model()