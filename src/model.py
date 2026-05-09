import torch.nn as nn
from torchvision import models

def get_model(num_classes=4, fine_tune=False):
    """
    Builds a ResNet-50 model adapted for Alzheimer's disease classification.

    Transfer learning strategy:
    - Pretrained ImageNet weights are loaded to leverage learned visual features.
    - All backbone layers are frozen to prevent overfitting on limited medical data.
    - Only the final fully connected layer is replaced and trained from scratch,
      mapping ResNet-50 features to 4 Alzheimer stages:
        0: MildDemented
        1: ModerateDemented
        2: NonDemented
        3: VeryMildDemented

    Args:
        num_classes (int): Number of output classes. Default is 4.
        fine_tune (bool): If True, unfreezes the last residual block (layer4)
                          to allow domain-specific feature learning. Default is False.

    Returns:
        model (nn.Module): Modified ResNet-50 ready for training.
    """
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

    # Freeze all pretrained layers
    for param in model.parameters():
        param.requires_grad = False

    if fine_tune:
        # Unfreeze layer4 (last residual block) for domain-specific fine-tuning
        # A lower learning rate must be used to avoid destroying pretrained weights
        for param in model.layer4.parameters():
            param.requires_grad = True

    # Replace final layer with a classifier for num_classes outputs
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    return model