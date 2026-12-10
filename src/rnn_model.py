
import torch
import torch.nn as nn
from torchvision import models


class MarineRNN(nn.Module):

    def __init__(
        self,
        num_classes=23,
        hidden_size=256,
        num_layers=2,
        pretrained=True
    ):
        super().__init__()

        # ResNet18 feature extractor
        weights = (
            models.ResNet18_Weights.DEFAULT
            if pretrained else None
        )

        resnet = models.resnet18(weights=weights)

        # Remove the final classification layer
        self.feature_extractor = nn.Sequential(
            *list(resnet.children())[:-2]
        )

        # Freeze CNN initially
        for param in self.feature_extractor.parameters():
            param.requires_grad = False

        # CNN output: [batch, 512, 7, 7]
        # Convert spatial features into a sequence
        self.pool = nn.AdaptiveAvgPool2d((7, 7))

        # Each of the 7 sequence steps has 512 features
        self.rnn = nn.RNN(
            input_size=512,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.3 if num_layers > 1 else 0
        )

        self.dropout = nn.Dropout(0.3)

        self.classifier = nn.Linear(
            hidden_size,
            num_classes
        )

    def unfreeze_cnn(self):

        # Fine-tune the final ResNet block
        for param in self.feature_extractor[7].parameters():
            param.requires_grad = True

    def unfreeze_all(self):

        for param in self.feature_extractor.parameters():
            param.requires_grad = True

    def forward(self, x):

        # Extract CNN features
        features = self.feature_extractor(x)

        # Ensure 7 x 7 spatial feature map
        features = self.pool(features)

        # [B, 512, 7, 7] -> [B, 49, 512]
        batch_size = features.size(0)

        features = features.flatten(2)
        features = features.transpose(1, 2)

        # Process spatial sequence
        rnn_output, hidden = self.rnn(features)

        # Use final sequence output
        final_features = rnn_output[:, -1, :]

        final_features = self.dropout(final_features)

        return self.classifier(final_features)
