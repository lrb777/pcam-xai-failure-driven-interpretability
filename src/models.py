import torch.nn as nn
from torchvision.models import (
    ResNet50_Weights,
    ViT_B_16_Weights,
    resnet50,
    vit_b_16,
)


def build_resnet50(pretrained: bool = True, freeze_backbone: bool = False):
    weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = resnet50(weights=weights)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, 1)
    return model


def build_vit_b16(pretrained: bool = True, freeze_backbone: bool = False):
    weights = ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
    model = vit_b_16(weights=weights)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    # ViT head: heads.head is a Linear(768, 1000) for ImageNet
    in_features = model.heads.head.in_features
    model.heads.head = nn.Linear(in_features, 1)
    return model

