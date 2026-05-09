from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
import torch
from collections import defaultdict

def get_transform():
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
    transform = get_transform()

    full_dataset = datasets.ImageFolder(
        root=path,
        transform=transform
    )

    if use_subset:
        dataset = create_balanced_subset(
            full_dataset,
            samples_per_class=samples_per_class
        )
    else:
        dataset = full_dataset

    # Get labels for stratification
    if hasattr(dataset, 'samples'):
        targets = [label for _, label in dataset.samples]
    else:
        targets = [dataset.dataset.samples[i][1] for i in dataset.indices]

    indices = list(range(len(dataset)))

    # Stratified split ensures equal class representation in train and val sets
    train_indices, val_indices = train_test_split(
        indices,
        test_size=1 - train_split,
        stratify=targets,
        random_state=42
    )

    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)

    # num_workers=4 for parallel data loading, pin_memory=True for faster GPU transfer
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

    return train_loader, val_loader, full_dataset