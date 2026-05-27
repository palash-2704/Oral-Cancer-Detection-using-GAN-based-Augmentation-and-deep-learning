"""Simplified StyleGAN components for oral cancer image generation."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class PixelNorm(nn.Module):
    """Normalize latent vectors channel-wise for stable mapping."""

    def __init__(self, epsilon: float = 1e-8) -> None:
        super().__init__()
        self.epsilon = epsilon

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(torch.mean(x**2, dim=1, keepdim=True) + self.epsilon)


class MappingNetwork(nn.Module):
    """Map input latent vectors z into disentangled style vectors w."""

    def __init__(self, z_dim: int = 128, w_dim: int = 128, num_layers: int = 6) -> None:
        super().__init__()
        layers = [PixelNorm()]

        for layer_index in range(num_layers):
            in_features = z_dim if layer_index == 0 else w_dim
            layers.append(nn.Linear(in_features, w_dim))
            layers.append(nn.LeakyReLU(0.2, inplace=True))

        self.network = nn.Sequential(*layers)
        self.register_buffer("w_avg", torch.zeros(w_dim))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.network(z)

    @torch.no_grad()
    def update_w_avg(self, w: torch.Tensor, decay: float = 0.995) -> None:
        """Track a moving average of styles for truncation during sampling."""
        batch_average = w.mean(dim=0)
        self.w_avg.copy_(self.w_avg.lerp(batch_average, 1.0 - decay))


class NoiseInjection(nn.Module):
    """Inject per-pixel Gaussian noise with a learned scale."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor, noise: torch.Tensor | None = None) -> torch.Tensor:
        if noise is None:
            noise = torch.randn(
                x.size(0),
                1,
                x.size(2),
                x.size(3),
                device=x.device,
                dtype=x.dtype,
            )
        return x + self.weight * noise


class AdaIN(nn.Module):
    """Adaptive instance normalization controlled by the style vector."""

    def __init__(self, channels: int, w_dim: int) -> None:
        super().__init__()
        self.instance_norm = nn.InstanceNorm2d(channels)
        self.style = nn.Linear(w_dim, channels * 2)

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        style = self.style(w)
        scale, shift = style.chunk(2, dim=1)
        scale = scale.unsqueeze(-1).unsqueeze(-1) + 1.0
        shift = shift.unsqueeze(-1).unsqueeze(-1)
        normalized = self.instance_norm(x)
        return scale * normalized + shift


class StyledConvBlock(nn.Module):
    """Convolutional block with noise injection and AdaIN styling."""

    def __init__(self, in_channels: int, out_channels: int, w_dim: int, upsample: bool = False) -> None:
        super().__init__()
        self.upsample = upsample
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.noise = NoiseInjection(out_channels)
        self.activation = nn.LeakyReLU(0.2, inplace=True)
        self.adain = AdaIN(out_channels, w_dim)

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        if self.upsample:
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)

        x = self.conv(x)
        x = self.noise(x)
        x = self.activation(x)
        x = self.adain(x, w)
        return x


class Generator(nn.Module):
    """Simplified StyleGAN generator with a learned constant input."""

    def __init__(self, z_dim: int = 128, w_dim: int = 128, base_channels: int = 256) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.w_dim = w_dim
        self.mapping = MappingNetwork(z_dim=z_dim, w_dim=w_dim, num_layers=6)
        self.constant = nn.Parameter(torch.randn(1, base_channels, 4, 4))

        self.blocks = nn.ModuleList(
            [
                StyledConvBlock(base_channels, base_channels, w_dim, upsample=False),
                StyledConvBlock(base_channels, base_channels, w_dim, upsample=False),
                StyledConvBlock(base_channels, base_channels // 2, w_dim, upsample=True),
                StyledConvBlock(base_channels // 2, base_channels // 2, w_dim, upsample=False),
                StyledConvBlock(base_channels // 2, base_channels // 4, w_dim, upsample=True),
                StyledConvBlock(base_channels // 4, base_channels // 4, w_dim, upsample=False),
                StyledConvBlock(base_channels // 4, base_channels // 8, w_dim, upsample=True),
                StyledConvBlock(base_channels // 8, base_channels // 8, w_dim, upsample=False),
                StyledConvBlock(base_channels // 8, base_channels // 16, w_dim, upsample=True),
                StyledConvBlock(base_channels // 16, base_channels // 16, w_dim, upsample=False),
                StyledConvBlock(base_channels // 16, base_channels // 32, w_dim, upsample=True),
                StyledConvBlock(base_channels // 32, base_channels // 32, w_dim, upsample=False),
            ]
        )
        self.to_rgb = nn.Conv2d(base_channels // 32, 3, kernel_size=1)

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(module.weight, a=0.2, nonlinearity="leaky_relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        z: torch.Tensor,
        z_mix: torch.Tensor | None = None,
        truncation_psi: float = 1.0,
        update_w_avg: bool = False,
    ) -> torch.Tensor:
        w = self.mapping(z)
        if self.training and update_w_avg:
            self.mapping.update_w_avg(w.detach())

        styles = [w] * len(self.blocks)
        if z_mix is not None:
            w_mix = self.mapping(z_mix)
            mixing_cutoff = torch.randint(1, len(self.blocks), (1,), device=z.device).item()
            styles = [w] * mixing_cutoff + [w_mix] * (len(self.blocks) - mixing_cutoff)

        if truncation_psi < 1.0:
            w_avg = self.mapping.w_avg.unsqueeze(0)
            styles = [w_avg + truncation_psi * (style - w_avg) for style in styles]

        x = self.constant.expand(z.size(0), -1, -1, -1)

        for block, style in zip(self.blocks, styles):
            x = block(x, style)

        image = torch.tanh(self.to_rgb(x))
        return image


class MinibatchStdDev(nn.Module):
    """Append a minibatch standard deviation feature map for collapse resistance."""

    def __init__(self, epsilon: float = 1e-8) -> None:
        super().__init__()
        self.epsilon = epsilon

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_std = torch.sqrt(x.var(dim=0, unbiased=False) + self.epsilon)
        mean_std = batch_std.mean().view(1, 1, 1, 1)
        std_map = mean_std.expand(x.size(0), 1, x.size(2), x.size(3))
        return torch.cat([x, std_map], dim=1)


class DiscriminatorBlock(nn.Module):
    """Two-convolution discriminator block with optional downsampling."""

    def __init__(self, in_channels: int, out_channels: int, downsample: bool = True) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.activation = nn.LeakyReLU(0.2, inplace=True)
        self.downsample = downsample
        self.pool = nn.AvgPool2d(kernel_size=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.activation(self.conv1(x))
        x = self.activation(self.conv2(x))
        if self.downsample:
            x = self.pool(x)
        return x


class Discriminator(nn.Module):
    """CNN discriminator that scores 128x128 RGB images as real or fake."""

    def __init__(self, image_channels: int = 3, base_channels: int = 32) -> None:
        super().__init__()
        channels = [
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
            base_channels * 8,
        ]

        blocks = []
        in_channels = image_channels
        for out_channels in channels:
            blocks.append(DiscriminatorBlock(in_channels, out_channels, downsample=True))
            in_channels = out_channels

        self.features = nn.Sequential(*blocks)
        self.minibatch_stddev = MinibatchStdDev()
        self.final_conv = nn.Conv2d(channels[-1] + 1, channels[-1], kernel_size=3, padding=1)
        self.final_activation = nn.LeakyReLU(0.2, inplace=True)
        self.classifier = nn.Linear(channels[-1] * 4 * 4, 1)

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(module.weight, a=0.2, nonlinearity="leaky_relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.minibatch_stddev(x)
        x = self.final_activation(self.final_conv(x))
        x = x.view(x.size(0), -1)
        return self.classifier(x)


def count_parameters(model: nn.Module) -> int:
    """Return the number of trainable parameters in a model."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
