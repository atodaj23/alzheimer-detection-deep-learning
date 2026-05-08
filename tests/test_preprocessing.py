from src.preprocessing import get_dataloaders

def test_dataloader_output_shape():
    train_loader, val_loader, _ = get_dataloaders("data/OriginalDataset")

    images, labels = next(iter(train_loader))

    assert images.shape[1:] == (3, 224, 224)
    assert len(labels) > 0