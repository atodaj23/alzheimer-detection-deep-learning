import torch
import torch.nn as nn
import torch.optim as optim

from preprocessing import get_dataloaders
from model import get_model


def calculate_class_weights(dataset, device):
    targets = [label for _, label in dataset.samples]
    class_counts = torch.bincount(torch.tensor(targets))

    total_samples = len(targets)
    num_classes = len(class_counts)

    class_weights = total_samples / (num_classes * class_counts.float())
    class_weights = class_weights.to(device)

    return class_weights, class_counts


def train_model():
    DATA_PATH = "data/AugmentedAlzheimerDataset"

    num_epochs = 5
    learning_rate = 0.001
    batch_size = 32

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    train_loader, val_loader, full_dataset = get_dataloaders(
        path=DATA_PATH,
        batch_size=batch_size,
        train_split=0.8,
        use_subset=True,
        samples_per_class=3000
    )

    print("Class order:", full_dataset.class_to_idx)

    class_weights, class_counts = calculate_class_weights(full_dataset, device)
    print("Full dataset class counts:", class_counts.tolist())
    print("Class weights:", class_weights.tolist())

    model = get_model(num_classes=4)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.fc.parameters(), lr=learning_rate)

    best_val_acc = 0.0
    best_epoch = 0

    for epoch in range(num_epochs):
        model.train()

        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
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

        val_epoch_loss = val_loss / len(val_loader)
        val_accuracy = 100 * val_correct / val_total

        print(
            f"Epoch [{epoch + 1}/{num_epochs}] "
            f"Train Loss: {train_epoch_loss:.4f} "
            f"Train Acc: {train_accuracy:.2f}% "
            f"Val Loss: {val_epoch_loss:.4f} "
            f"Val Acc: {val_accuracy:.2f}%"
        )

        if val_accuracy > best_val_acc:
            best_val_acc = val_accuracy
            best_epoch = epoch + 1
            torch.save(model.state_dict(), "resnet50_augmented_subset.pth")
            print(f"Best model saved at epoch {best_epoch}")

    print(f"Training completed. Best validation accuracy: {best_val_acc:.2f}%")
    print(f"Best epoch: {best_epoch}")


if __name__ == "__main__":
    train_model()