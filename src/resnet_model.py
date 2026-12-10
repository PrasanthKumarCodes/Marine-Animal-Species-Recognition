
import torch.nn as nn
from torchvision import models


class MarineResNet(nn.Module):

    def __init__(self, num_classes=23, pretrained=False):
        super().__init__()

        weights = (
            models.ResNet18_Weights.DEFAULT
            if pretrained else None
        )

        self.resnet = models.resnet18(weights=weights)

        input_features = self.resnet.fc.in_features

        self.resnet.fc = nn.Linear(
            input_features,
            num_classes
        )

    def forward(self, x):
        return self.resnet(x)
