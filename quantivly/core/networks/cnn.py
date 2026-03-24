import torch.nn as nn


class CNN(nn.Module):
    """A compact three-block convolutional neural network for image classification.

    The network consists of three Conv → BatchNorm → ReLU → Pool blocks
    followed by a global average pool, then a dropout-regularised linear
    classifier.

    Attributes:
        features: Sequential feature-extraction backbone.
        classifier: Sequential classification head (Flatten → Dropout → Linear).
    """

    def __init__(self, in_channels: int, num_classes: int, dropout: float = 0.3):
        """Build the CNN.

        Args:
            in_channels: Number of input image channels (1 for grayscale, 3 for RGB).
            num_classes: Number of output classes.
            dropout: Dropout probability applied before the final linear layer.
        """
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        """Run a forward pass through the network.

        Args:
            x: Input tensor of shape ``(N, in_channels, H, W)``.

        Returns:
            Logit tensor of shape ``(N, num_classes)``.
        """
        return self.classifier(self.features(x))
