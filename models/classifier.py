"""EfficientNet-based binary classifier for oral cancer detection."""

from __future__ import annotations

from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
from torch import nn


def build_efficientnet_classifier(
    num_classes: int = 2,
    dropout_rate: float = 0.4,
    pretrained: bool = True,
) -> nn.Module:
    """Create an EfficientNet-B0 classifier with a custom binary head."""
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = efficientnet_b0(weights=weights)

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout_rate),
        nn.Linear(in_features, num_classes),
    )
    return model
