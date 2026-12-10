
import torch
import torch.nn as nn
from torchvision import models


class MarineGRU(nn.Module):

    def __init__(
        self,
        num_classes=23,
        hidden_size=256,
        num_layers=2,
        pretrained=True
    ):
        super().__init__()

        # Load pretrained ResNet18
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        resnet = models.resnet18(weights=weights)

        # CNN feature extractor
        self.feature_extractor = nn.Sequential(
            *list(resnet.children())[:-2]
        )

        # Freeze CNN initially
        for param in self.feature_extractor.parameters():
            param.requires_grad = False

        # Convert spatial features into a sequence
        self.pool = nn.AdaptiveAvgPool2d((7, 7))

        # GRU layer
        self.gru = nn.GRU(
            input_size=512,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.3 if num_layers > 1 else 0
        )

        self.dropout = nn.Dropout(0.3)

        # Classification layer
        self.classifier = nn.Linear(hidden_size, num_classes)

    def unfreeze_cnn(self):
        # Unfreeze ResNet18 layer4
        for param in self.feature_extractor[7].parameters():
            param.requires_grad = True

    def unfreeze_all(self):
        for param in self.feature_extractor.parameters():
            param.requires_grad = True

    def forward(self, x):

        features = self.feature_extractor(x)

        features = self.pool(features)

        # Convert feature map into sequence
        # Shape: [batch, 49, 512]
        features = features.flatten(2).transpose(1, 2)

        gru_output, hidden = self.gru(features)

        # Use the final time-step output
        final_features = gru_output[:, -1, :]

        final_features = self.dropout(final_features)

        output = self.classifier(final_features)

        return output
