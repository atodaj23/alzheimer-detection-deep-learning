# src/preprocessing.py

from torchvision import datasets, transforms
from torch.utils.data import DataLoader


def get_dataloader(path):
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),  
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    dataset = datasets.ImageFolder(
        root=path,
        transform=transform
    )

    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=True
    )

    return loader