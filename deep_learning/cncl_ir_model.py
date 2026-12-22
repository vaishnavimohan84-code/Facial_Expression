"""
deep_learning/cncl_ir_model.py - Algorithm 3 (proposed): Counterfactual
Nuisance-Cycle Learning (CNCL-IR).

Components
  * backbone            - shared convolutional feature extractor
  * emotion_encoder     - emotion-relevant latent code  z_e
  * nuisance_encoder    - nuisance latent code (pose, illumination, identity...) z_n
  * decode()            - reconstruction / counterfactual generation from (z_e, z_n')
  * classifier          - emotion classification from z_e only
Counterfactual intervention: swap z_n with another sample's nuisance code,
decode, re-encode and require the emotion prediction / codes to be unchanged
(cycle consistency).  Identical to the notebook so checkpoints load directly.
"""
import torch
import torch.nn as nn

from deep_learning.cnn_model import ConvBlock, NUM_CLASSES


class CNCLIR(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, latent_dim=96, nuisance_dim=48):
        super().__init__()
        self.backbone = nn.Sequential(ConvBlock(1, 32), ConvBlock(32, 64),
                                      ConvBlock(64, 128), nn.AdaptiveAvgPool2d((1, 1)))
        self.emotion_encoder = nn.Sequential(nn.Linear(128, latent_dim), nn.ReLU(),
                                             nn.Linear(latent_dim, latent_dim))
        self.nuisance_encoder = nn.Sequential(nn.Linear(128, nuisance_dim), nn.ReLU(),
                                              nn.Linear(nuisance_dim, nuisance_dim))
        self.classifier = nn.Sequential(nn.Linear(latent_dim, 128), nn.ReLU(),
                                        nn.Dropout(.3), nn.Linear(128, num_classes))
        self.decoder_fc = nn.Sequential(nn.Linear(latent_dim + nuisance_dim, 256), nn.ReLU(),
                                        nn.Linear(256, 128 * 6 * 6), nn.ReLU())
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.Conv2d(16, 1, 3, padding=1), nn.Tanh(),
        )

    def encode(self, x):
        f = self.backbone(x).flatten(1)
        return self.emotion_encoder(f), self.nuisance_encoder(f)

    def decode(self, ze, zn):
        h = self.decoder_fc(torch.cat([ze, zn], dim=1)).view(-1, 128, 6, 6)
        return self.decoder_conv(h)

    def forward(self, x, return_features=False):
        ze, zn = self.encode(x)
        logits = self.classifier(ze)
        recon = self.decode(ze, zn)
        if return_features:
            return logits, ze
        return logits, recon, ze, zn
