"""Evaluate the saved EfficientNet classifier on the held-out test set."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from models.classifier import build_efficientnet_classifier
from utils.config import DEVICE
from utils.metrics import accuracy, f1_score, plot_confusion_matrix, precision, recall


MODEL_PATH = Path("outputs/models/best_classifier.pth")
CONFUSION_MATRIX_PATH = Path("outputs/plots/confusion_matrix.png")
IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
BATCH_SIZE = 16


@dataclass(frozen=True)
class Sample:
    """Stored test sample metadata."""

    path: str
    label: int
    source: str


class ClassificationDataset(Dataset):
    """Dataset for evaluating saved sample lists."""

    def __init__(self, samples: List[Sample], transform: transforms.Compose) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        image = Image.open(sample.path).convert("RGB")
        return self.transform(image), sample.label


def get_eval_transform() -> transforms.Compose:
    """Return evaluation preprocessing."""
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def main() -> None:
    """Load the best checkpoint and evaluate it on the saved test split."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {MODEL_PATH}")

    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    samples = [Sample(**sample) for sample in checkpoint["test_samples"]]
    dataset = ClassificationDataset(samples, transform=get_eval_transform())
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = build_efficientnet_classifier(dropout_rate=checkpoint.get("dropout_rate", 0.4)).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    y_true = []
    y_pred = []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(DEVICE, non_blocking=True)
            outputs = model(images)
            predictions = outputs.argmax(dim=1).cpu().tolist()
            y_true.extend(labels.tolist())
            y_pred.extend(predictions)

    results = {
        "accuracy": accuracy(y_true, y_pred),
        "precision": precision(y_true, y_pred),
        "recall": recall(y_true, y_pred),
        "f1_score": f1_score(y_true, y_pred),
    }

    plot_confusion_matrix(
        y_true,
        y_pred,
        class_names=("Normal", "Cancer"),
        save_path=str(CONFUSION_MATRIX_PATH),
    )

    print("Final Results:")
    print(f"Accuracy: {results['accuracy']:.4f}")
    print(f"Precision: {results['precision']:.4f}")
    print(f"Recall: {results['recall']:.4f}")
    print(f"F1-score: {results['f1_score']:.4f}")


if __name__ == "__main__":
    main()
