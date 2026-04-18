from src.preprocessing import get_dataloader

def test_dataloader_output_shape():
    loader = get_dataloader("data/OriginalDataset")

    images, labels = next(iter(loader))

    assert images.shape[1:] == (3, 224, 224)
    assert len(labels) > 0