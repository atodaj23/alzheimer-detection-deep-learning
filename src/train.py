# Config
AUGMENTED_DATA_PATH = "data/AugmentedAlzheimerDataset"
ORIGINAL_DATA_PATH = "data/OriginalDataset"
NUM_EPOCHS = 20
BATCH_SIZE = 32
SAVE_PATH_ACC = "resnet50_exp08_best_acc.pth"
SAVE_PATH_RECALL = "resnet50_exp08_best_vmd_recall.pth"
USE_SUBSET = False
DEEP_FINE_TUNE = True
# early stopping patience: stop if val accuracy does not improve for 5 epochs
EARLY_STOPPING_PATIENCE = 5
VMD_CLASS_INDEX = 3

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix

from preprocessing import get_dataloaders, get_original_val_test_loaders
from model import get_model


def calculate_class_weights(dataset, device):
    targets = [label for _, label in dataset.samples]
    class_counts = torch.bincount(torch.tensor(targets))

    total_samples = len(targets)
    num_classes = len(class_counts)
    class_weights = total_samples / (num_classes * class_counts.float())

    # conservative boost for VeryMildDemented to improve early-stage recall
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
 
def evaluate(model, loader, criterion, device, class_names, set_name="Validation"):
    model.eval()
 
    total_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy = 100 * correct / total
    avg_loss = total_loss / len(loader)
    vmd_recall = compute_vmd_recall(all_labels, all_preds, VMD_CLASS_INDEX)

    print(f"\n{set_name} Results:")
    print(f"  Loss: {avg_loss:.4f} | Accuracy: {accuracy:.2f}% | VMD Recall: {vmd_recall:.4f}")
    print(f"\n  Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))
    print(f"  Confusion Matrix:")
    print(confusion_matrix(all_labels, all_preds))

    return avg_loss, accuracy, vmd_recall, all_preds, all_labels

def train_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # training data: full augmented dataset
    train_loader, _, aug_full_dataset = get_dataloaders(
        path=AUGMENTED_DATA_PATH,
        batch_size=BATCH_SIZE,
        train_split=0.8,
        use_subset=USE_SUBSET
    )

    print("Augmented dataset class order:", aug_full_dataset.class_to_idx)

    # validation and test data: original dataset only
    # Val: used for checkpoint selection and early stopping
    # Test: used only once after training for final evaluation
    val_loader, test_loader, orig_full_dataset = get_original_val_test_loaders(
        path=ORIGINAL_DATA_PATH,
        batch_size=BATCH_SIZE
    )
    class_names = orig_full_dataset.classes

    # class weights computed from augmented dataset distribution
    class_weights, class_counts = calculate_class_weights(aug_full_dataset, device)
    print("Augmented dataset class counts:", class_counts.tolist())
    print("Class weights (VMD boosted 1.25x):", class_weights.tolist())

    model = get_model(num_classes=4, deep_fine_tune=DEEP_FINE_TUNE)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # differential learning rates with weight decay for regularization
    optimizer = optim.Adam([
        {"params": model.layer3.parameters(), "lr": 1e-5},
        {"params": model.layer4.parameters(), "lr": 1e-5},
        {"params": model.fc.parameters(), "lr": 1e-3}
    ], weight_decay=1e-4)

    # ReduceLROnPlateau: reduces lr when val accuracy stops improving
    # patience=2: reduce after 2 epochs of no improvement
    # factor=0.5: halve the learning rate
    # mode='max': we are maximizing validation accuracy
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode='max',
        factor=0.5,
        patience=2
    )

    best_val_acc = 0.0
    best_vmd_recall = 0.0
    best_acc_epoch = 0
    best_recall_epoch = 0
    # early stopping counter
    epochs_no_improve = 0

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

        # evaluate on validation set (original dataset)
        model.eval()
        val_preds = []
        val_labels_list = []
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
                val_preds.extend(predicted.cpu().numpy())
                val_labels_list.extend(labels.cpu().numpy())

        val_epoch_loss = val_loss / len(val_loader)
        val_accuracy = 100 * val_correct / val_total
        vmd_recall = compute_vmd_recall(val_labels_list, val_preds, VMD_CLASS_INDEX)

        # get current learning rates for logging
        current_lr_backbone = optimizer.param_groups[0]['lr']
        current_lr_fc = optimizer.param_groups[2]['lr']

        print(
            f"Epoch [{epoch + 1}/{NUM_EPOCHS}] "
            f"Train Loss: {train_epoch_loss:.4f} "
            f"Train Acc: {train_accuracy:.2f}% "
            f"Val Loss: {val_epoch_loss:.4f} "
            f"Val Acc: {val_accuracy:.2f}% "
            f"VMD Recall: {vmd_recall:.4f} "
            f"LR backbone: {current_lr_backbone:.2e} "
            f"LR fc: {current_lr_fc:.2e}"
        )

        # step scheduler based on validation accuracy
        scheduler.step(val_accuracy)

        # save best model by overall validation accuracy
        if val_accuracy > best_val_acc:
            best_val_acc = val_accuracy
            best_acc_epoch = epoch + 1
            epochs_no_improve = 0
            torch.save(model.state_dict(), SAVE_PATH_ACC)
            print(f"  -> Best accuracy model saved at epoch {best_acc_epoch} ({best_val_acc:.2f}%)")
        else:
            epochs_no_improve += 1

        # save best model by VeryMildDemented recall
        if vmd_recall > best_vmd_recall:
            best_vmd_recall = vmd_recall
            best_recall_epoch = epoch + 1
            torch.save(model.state_dict(), SAVE_PATH_RECALL)
            print(f"  -> Best VMD recall model saved at epoch {best_recall_epoch} ({best_vmd_recall:.4f})")

        # early stopping check
        if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
            print(f"\nEarly stopping triggered at epoch {epoch + 1} "
                  f"(no improvement in val accuracy for {EARLY_STOPPING_PATIENCE} epochs)")
            break

    print(f"\nTraining completed.")
    print(f"Best validation accuracy: {best_val_acc:.2f}% at epoch {best_acc_epoch}")
    print(f"Best VeryMildDemented recall: {best_vmd_recall:.4f} at epoch {best_recall_epoch}")

    # final test set evaluation
    print("\n" + "="*60)
    print("FINAL TEST SET EVALUATION (OriginalDataset - unseen data)")
    print("="*60)

    # evaluate best accuracy model on test set
    print("\n[1] Best Accuracy Model (epoch {})".format(best_acc_epoch))
    model.load_state_dict(torch.load(SAVE_PATH_ACC, weights_only=True))
    evaluate(model, test_loader, criterion, device, class_names,
             set_name="Test Set - Best Accuracy Model")

    # evaluate best VMD recall model on test set
    print("\n[2] Best VMD Recall Model (epoch {})".format(best_recall_epoch))
    model.load_state_dict(torch.load(SAVE_PATH_RECALL, weights_only=True))
    evaluate(model, test_loader, criterion, device, class_names,
             set_name="Test Set - Best VMD Recall Model")

if __name__ == "__main__":
    train_model()