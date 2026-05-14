from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
import torch
from collections import defaultdict


def get_train_transform():
    """
    Training transform with medically reasonable augmentation.
    Applied only to training data to improve generalization.
    Augmentations are conservative to preserve MRI structural features:
    - RandomHorizontalFlip: brain is roughly symmetric
    - RandomRotation: small angle to simulate scan positioning variation
    - RandomAffine: small translation and scale to simulate patient movement
    """
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=5),
        transforms.RandomAffine(
            degrees=0,
            translate=(0.05, 0.05),
            scale=(0.95, 1.05)
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])


def get_eval_transform():
    """
    Deterministic evaluation transform.
    Applied to validation and test sets only.
    No augmentation to ensure consistent and reproducible evaluation.
    """
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])


def create_balanced_subset(dataset, samples_per_class=1000):
    class_indices = defaultdict(list)

    for index, (_, label) in enumerate(dataset.samples):
        class_indices[label].append(index)

    selected_indices = []

    for label, indices in class_indices.items():
        selected_indices.extend(indices[:samples_per_class])

    return Subset(dataset, selected_indices)


def get_dataloaders(path, batch_size=32, train_split=0.8, use_subset=False, samples_per_class=1000):
    # Load dataset twice with different transforms
    train_dataset_full = datasets.ImageFolder(
        root=path,
        transform=get_train_transform()
    )
    eval_dataset_full = datasets.ImageFolder(
        root=path,
        transform=get_eval_transform()
    )

    if use_subset:
        train_dataset_full = create_balanced_subset(
            train_dataset_full,
            samples_per_class=samples_per_class
        )
        eval_dataset_full = create_balanced_subset(
            eval_dataset_full,
            samples_per_class=samples_per_class
        )

    # get labels for stratification
    if hasattr(train_dataset_full, 'samples'):
        targets = [label for _, label in train_dataset_full.samples]
    else:
        targets = [train_dataset_full.dataset.samples[i][1]
                   for i in train_dataset_full.indices]

    indices = list(range(len(targets)))

    # stratified split — same indices applied to both transform versions
    train_indices, val_indices = train_test_split(
        indices,
        test_size=1 - train_split,
        stratify=targets,
        random_state=42
    )

    # train subset uses augmented transform
    train_dataset = Subset(train_dataset_full, train_indices)
    # Val subset uses eval transform
    val_dataset = Subset(eval_dataset_full, val_indices)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    # return the eval version of the full dataset for class weights
    return train_loader, val_loader, eval_dataset_full


def get_original_val_test_loaders(path, batch_size=32):
    full_dataset = datasets.ImageFolder(
        root=path,
        transform=get_eval_transform()
    )

    targets = [label for _, label in full_dataset.samples]
    indices = list(range(len(full_dataset)))

    val_indices, test_indices = train_test_split(
        indices,
        test_size=0.5,
        stratify=targets,
        random_state=42
    )

    val_dataset = Subset(full_dataset, val_indices)
    test_dataset = Subset(full_dataset, test_indices)

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    print(f"Original dataset: {len(full_dataset)} total images")
    print(f"Val set: {len(val_dataset)} images | Test set: {len(test_dataset)} images")

    return val_loader, test_loader, full_dataset