from __future__ import annotations

import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SmallUNet(nn.Module):
    def __init__(self, in_channels: int, classes: int = 1, base: int = 32, dropout: float = 0.1) -> None:
        super().__init__()
        self.enc1 = ConvBlock(in_channels, base, dropout)
        self.enc2 = ConvBlock(base, base * 2, dropout)
        self.enc3 = ConvBlock(base * 2, base * 4, dropout)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = ConvBlock(base * 4, base * 2, dropout)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = ConvBlock(base * 2, base, dropout)
        self.out = nn.Conv2d(base, classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        d2 = self.up2(e3)
        if d2.shape[-2:] != e2.shape[-2:]:
            d2 = nn.functional.interpolate(d2, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)
        if d1.shape[-2:] != e1.shape[-2:]:
            d1 = nn.functional.interpolate(d1, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return self.out(d1)


def build_unet(
    in_channels: int,
    classes: int = 1,
    encoder: str = "resnet18",
    encoder_weights: str | None = "imagenet",
    dropout: float = 0.1,
    prefer_smp: bool = True,
) -> nn.Module:
    if prefer_smp:
        try:
            import segmentation_models_pytorch as smp

            try:
                return smp.Unet(
                    encoder_name=encoder,
                    encoder_weights=encoder_weights,
                    in_channels=in_channels,
                    classes=classes,
                    activation=None,
                    decoder_attention_type=None,
                )
            except Exception:
                return smp.Unet(
                    encoder_name=encoder,
                    encoder_weights=None,
                    in_channels=in_channels,
                    classes=classes,
                    activation=None,
                )
        except Exception:
            pass
    return SmallUNet(in_channels=in_channels, classes=classes, dropout=dropout)
