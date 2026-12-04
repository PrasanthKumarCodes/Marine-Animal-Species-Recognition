
import torch.nn as nn


class MarineAnimalMLP(nn.Module):

    def __init__(self, num_classes=23):
        super(MarineAnimalMLP, self).__init__()

        self.flatten = nn.Flatten()

        self.network = nn.Sequential(
            nn.Linear(3 * 128 * 128, 256),
            nn.ReLU(),

            nn.Linear(256, 128),
            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.flatten(x)
        return self.network(x)
