from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split, Subset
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

    train_size = int(train_split * len(dataset))
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, val_loader, full_dataset