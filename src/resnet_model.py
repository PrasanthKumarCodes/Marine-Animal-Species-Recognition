
import torch.nn as nn
from torchvision import models


class MarineResNet(nn.Module):

    def __init__(self, num_classes=23, pretrained=True):
        super().__init__()

        weights = (
            models.ResNet18_Weights.DEFAULT
            if pretrained else None
        )

        self.resnet = models.resnet18(weights=weights)

        input_features = self.resnet.fc.in_features

        self.resnet.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(input_features, num_classes)
        )

    def freeze_backbone(self):
        for param in self.resnet.parameters():
            param.requires_grad = False

        for param in self.resnet.fc.parameters():
            param.requires_grad = True

    def unfreeze_layer4(self):
        for param in self.resnet.layer4.parameters():
            param.requires_grad = True

    def unfreeze_all(self):
        for param in self.resnet.parameters():
            param.requires_grad = True

    def forward(self, x):
        return self.resnet(x)
