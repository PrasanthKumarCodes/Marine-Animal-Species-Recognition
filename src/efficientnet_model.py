
import torch.nn as nn
from torchvision import models


class MarineEfficientNet(nn.Module):

    def __init__(self, num_classes=23, pretrained=True):
        super().__init__()

        weights = (
            models.EfficientNet_B0_Weights.DEFAULT
            if pretrained else None
        )

        self.efficientnet = models.efficientnet_b0(
            weights=weights
        )

        input_features = (
            self.efficientnet.classifier[1].in_features
        )

        self.efficientnet.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(input_features, num_classes)
        )

    def freeze_backbone(self):

        for param in self.efficientnet.parameters():
            param.requires_grad = False

        for param in self.efficientnet.classifier.parameters():
            param.requires_grad = True

    def unfreeze_features(self):

        # Unfreeze the final feature blocks
        for param in self.efficientnet.features[5:].parameters():
            param.requires_grad = True

    def unfreeze_all(self):

        for param in self.efficientnet.parameters():
            param.requires_grad = True

    def forward(self, x):
        return self.efficientnet(x)
