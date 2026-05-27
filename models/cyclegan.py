"""Lightweight CycleGAN components for cancer-to-normal translation."""

from __future__ import annotations

from torch import nn


class ResidualBlock(nn.Module):
    """Simple residual block used in the CycleGAN generator."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3),
            nn.InstanceNorm2d(channels),
            nn.ReLU(True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3),
            nn.InstanceNorm2d(channels),
        )

    def forward(self, x):
        return x + self.block(x)


class ResNetGenerator(nn.Module):
    """ResNet-based image-to-image generator."""

    def __init__(self, input_channels: int = 3, output_channels: int = 3, base_channels: int = 64, num_blocks: int = 6) -> None:
        super().__init__()
        layers = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_channels, base_channels, kernel_size=7),
            nn.InstanceNorm2d(base_channels),
            nn.ReLU(True),
        ]

        current_channels = base_channels
        for _ in range(2):
            layers.extend(
                [
                    nn.Conv2d(current_channels, current_channels * 2, kernel_size=3, stride=2, padding=1),
                    nn.InstanceNorm2d(current_channels * 2),
                    nn.ReLU(True),
                ]
            )
            current_channels *= 2

        for _ in range(num_blocks):
            layers.append(ResidualBlock(current_channels))

        for _ in range(2):
            layers.extend(
                [
                    nn.ConvTranspose2d(current_channels, current_channels // 2, kernel_size=3, stride=2, padding=1, output_padding=1),
                    nn.InstanceNorm2d(current_channels // 2),
                    nn.ReLU(True),
                ]
            )
            current_channels //= 2

        layers.extend(
            [
                nn.ReflectionPad2d(3),
                nn.Conv2d(current_channels, output_channels, kernel_size=7),
                nn.Tanh(),
            ]
        )

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class PatchDiscriminator(nn.Module):
    """PatchGAN discriminator."""

    def __init__(self, input_channels: int = 3, base_channels: int = 64) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(input_channels, base_channels, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(base_channels * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(base_channels * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels * 4, base_channels * 8, kernel_size=4, stride=1, padding=1),
            nn.InstanceNorm2d(base_channels * 8),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels * 8, 1, kernel_size=4, stride=1, padding=1),
        )

    def forward(self, x):
        return self.network(x)


def count_parameters(model: nn.Module) -> int:
    """Return trainable parameter count."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
