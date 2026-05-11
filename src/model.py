import torch.nn as nn
from torchvision import models


def get_model(num_classes=4, fine_tune=False, deep_fine_tune=False):
    """
    Builds a ResNet-50 model adapted for Alzheimer's disease classification.
    Transfer learning strategy:
    - Pretrained ImageNet weights are loaded to leverage learned visual features.
    - All backbone layers are frozen by default to prevent overfitting.
    - fine_tune=True: unfreezes layer4 only.
    - deep_fine_tune=True: unfreezes both layer3 and layer4 for deeper
      domain-specific adaptation. Requires a lower learning rate to avoid
      destroying pretrained weights.
    Class mapping:
        0: MildDemented
        1: ModerateDemented
        2: NonDemented
        3: VeryMildDemented
    Args:
        num_classes (int): Number of output classes. Default is 4.
        fine_tune (bool): If True, unfreezes layer4 only. Default is False.
        deep_fine_tune (bool): If True, unfreezes layer3 and layer4.
                               Overrides fine_tune. Default is False.
    Returns:
        model (nn.Module): Modified ResNet-50 ready for training.
    """
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

    # freeze all pretrained layers
    for param in model.parameters():
        param.requires_grad = False

    if deep_fine_tune:
        # unfreeze layer3 and layer4 for deeper domain-specific fine-tuning
        for param in model.layer3.parameters():
            param.requires_grad = True
        for param in model.layer4.parameters():
            param.requires_grad = True
    elif fine_tune:
        for param in model.layer4.parameters():
            param.requires_grad = True

    # replace final layer with dropout + linear classifier
    # dropout (0.4) added for regularization to reduce overfitting
    model.fc = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(model.fc.in_features, num_classes)
    )
    return model