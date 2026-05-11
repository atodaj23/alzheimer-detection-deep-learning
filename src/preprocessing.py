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
    """
    Returns train and validation dataloaders from a single dataset path.
    Used for augmented dataset training split.
    """
    transform = get_transform()

    full_dataset = datasets.ImageFolder(root=path, transform=transform)

    if use_subset:
        dataset = create_balanced_subset(full_dataset, samples_per_class=samples_per_class)
    else:
        dataset = full_dataset

    # get labels for stratification
    if hasattr(dataset, 'samples'):
        targets = [label for _, label in dataset.samples]
    else:
        targets = [dataset.dataset.samples[i][1] for i in dataset.indices]

    indices = list(range(len(dataset)))

    # stratified split ensures equal class representation in train and val sets
    train_indices, val_indices = train_test_split(
        indices,
        test_size=1 - train_split,
        stratify=targets,
        random_state=42
    )
    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)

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

def get_original_val_test_loaders(path, batch_size=32):

    # splits the OriginalDataset into val (50%) and test (50%) using stratified split.
    # this separation ensures no data leakage between evaluation sets and
    # removes the risk of augmented copies appearing in validation or test.
    transform = get_transform()
    full_dataset = datasets.ImageFolder(root=path, transform=transform)

    targets = [label for _, label in full_dataset.samples]
    indices = list(range(len(full_dataset)))

    # stratified 50/50 split 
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