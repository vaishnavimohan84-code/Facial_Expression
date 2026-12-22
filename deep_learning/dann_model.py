"""
deep_learning/dann_model.py - Algorithm 2: Domain-Adversarial Neural Network (DANN).

Feature extractor + emotion classifier + domain classifier joined by a
Gradient Reversal Layer (GRL).  Identical to the notebook architecture.
At inference time only the feature extractor and emotion head are used.
"""
import torch
import torch.nn as nn

from deep_learning.cnn_model import ConvBlock, NUM_CLASSES


class GradientReversalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


def grad_reverse(x, lambd=1.0):
    return GradientReversalFunction.apply(x, lambd)


class DANN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.backbone = nn.Sequential(ConvBlock(1, 32), ConvBlock(32, 64),
                                      ConvBlock(64, 128), nn.AdaptiveAvgPool2d((1, 1)))
        self.feature_dim = 128
        self.emotion_head = nn.Sequential(nn.Flatten(), nn.Linear(128, 128), nn.ReLU(),
                                          nn.Dropout(.3), nn.Linear(128, num_classes))
        self.domain_head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(),
                                         nn.Dropout(.2), nn.Linear(64, 2))

    def extract(self, x):
        return self.backbone(x).flatten(1)

    def forward(self, x, alpha=1.0, return_features=False):
        f = self.extract(x)
        emotion = self.emotion_head(f)
        domain = self.domain_head(grad_reverse(f, alpha))
        if return_features:
            return emotion, f
        return emotion, domain
