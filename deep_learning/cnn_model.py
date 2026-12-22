"""
deep_learning/cnn_model.py - Algorithm 1: Convolutional Neural Network.

The architecture is identical to the one trained in
notebooks/FER_Deep_Learning_Project.ipynb so that saved checkpoints
(`CNN_model.pth`) load without any key mismatch.
Input: 1 x 48 x 48 grayscale image normalised to [-1, 1].
"""
import torch.nn as nn

NUM_CLASSES = 7


class ConvBlock(nn.Module):
    """Conv(3x3) - BatchNorm - ReLU [- MaxPool(2)]"""

    def __init__(self, in_ch, out_ch, pool=True):
        super().__init__()
        layers = [nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
                  nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)]
        if pool:
            layers.append(nn.MaxPool2d(2))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class CNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(1, 32), ConvBlock(32, 64), ConvBlock(64, 128),
            nn.Dropout2d(0.20), nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(128, 128), nn.ReLU(inplace=True),
            nn.Dropout(0.40), nn.Linear(128, num_classes),
        )

    def forward(self, x, return_features=False):
        f = self.features(x).flatten(1)
        logits = self.classifier[1:](f)
        return (logits, f) if return_features else logits
