from preprocessing import get_dataloader

def main():
    DATA_PATH = "data/OriginalDataset"
    train_loader = get_dataloader(DATA_PATH)
    images, labels = next(iter(train_loader))

    print("Images shape:", images.shape)
    print("Labels shape:", labels.shape)

if __name__ == "__main__":
    main()