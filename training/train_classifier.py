"""Train EfficientNet for oral cancer detection with and without GAN augmentation."""

from __future__ import annotations

import copy
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
import sys
from typing import Dict, Iterable, List, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch import nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from models.classifier import build_efficientnet_classifier
from utils.config import DEVICE
from utils.metrics import accuracy, f1_score, plot_confusion_matrix, precision, recall


SEED = 42
IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 25
LEARNING_RATE = 1e-4
EARLY_STOPPING_PATIENCE = 5
NUM_WORKERS = 0
DROPOUT_RATE = 0.4

DATASET_ROOT = Path("dataset")
GAN_NORMAL_DIR = Path("data_augmented/normal_generated")
MODEL_OUTPUT_PATH = Path("outputs/models/best_classifier.pth")
PLOTS_DIR = Path("outputs/plots")
RESULTS_OUTPUT_PATH = PLOTS_DIR / "classifier_results.json"
CLASS_NAMES = ("normal", "cancer")
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


@dataclass(frozen=True)
class Sample:
    """Simple sample record for image path and binary label."""

    path: str
    label: int
    source: str


class OralCancerClassificationDataset(Dataset):
    """Dataset wrapper for image classification samples."""

    def __init__(self, samples: Sequence[Sample], transform: transforms.Compose) -> None:
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        image = Image.open(sample.path).convert("RGB")
        image = self.transform(image)
        return image, sample.label


def set_seed(seed: int) -> None:
    """Set reproducible seeds for Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collect_image_paths(folder: Path) -> List[Path]:
    """Collect supported image paths recursively."""
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    return sorted(
        [
            path
            for path in folder.rglob("*")
            if path.is_file() and path.suffix.lower() in extensions
        ]
    )


def build_real_samples() -> List[Sample]:
    """Build the real-image sample list from the dataset directory."""
    samples: List[Sample] = []
    label_map = {"normal": 0, "cancer": 1}

    for class_name, label in label_map.items():
        for path in collect_image_paths(DATASET_ROOT / class_name):
            samples.append(Sample(path=str(path), label=label, source="real"))

    if not samples:
        raise RuntimeError("No real dataset images found in dataset/.")
    return samples


def build_generated_normal_samples() -> List[Sample]:
    """Collect generated normal images for augmentation."""
    if not GAN_NORMAL_DIR.exists():
        return []

    return [
        Sample(path=str(path), label=0, source="gan")
        for path in collect_image_paths(GAN_NORMAL_DIR)
    ]


def stratified_split(samples: Sequence[Sample]) -> Dict[str, List[Sample]]:
    """Create stratified 70/15/15 train/validation/test splits from real images."""
    labels = [sample.label for sample in samples]
    train_samples, temp_samples = train_test_split(
        list(samples),
        test_size=0.30,
        random_state=SEED,
        stratify=labels,
    )
    temp_labels = [sample.label for sample in temp_samples]
    val_samples, test_samples = train_test_split(
        temp_samples,
        test_size=0.50,
        random_state=SEED,
        stratify=temp_labels,
    )
    return {
        "train": list(train_samples),
        "val": list(val_samples),
        "test": list(test_samples),
    }


def get_transforms() -> Dict[str, transforms.Compose]:
    """Return train and evaluation transforms."""
    return {
        "train": transforms.Compose(
            [
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        ),
        "eval": transforms.Compose(
            [
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        ),
    }


def create_dataloaders(
    train_samples: Sequence[Sample],
    val_samples: Sequence[Sample],
    test_samples: Sequence[Sample],
) -> Dict[str, DataLoader]:
    """Create train, validation, and test dataloaders."""
    transforms_map = get_transforms()
    datasets = {
        "train": OralCancerClassificationDataset(train_samples, transforms_map["train"]),
        "val": OralCancerClassificationDataset(val_samples, transforms_map["eval"]),
        "test": OralCancerClassificationDataset(test_samples, transforms_map["eval"]),
    }

    return {
        split: DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=(split == "train"),
            num_workers=NUM_WORKERS,
            pin_memory=torch.cuda.is_available(),
        )
        for split, dataset in datasets.items()
    }


def run_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: Adam | None = None,
) -> Dict[str, float]:
    """Run one training or evaluation epoch."""
    is_training = optimizer is not None
    model.train(is_training)

    running_loss = 0.0
    targets: List[int] = []
    predictions: List[int] = []

    progress_bar = tqdm(dataloader, leave=False)
    for images, labels in progress_bar:
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        if is_training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_training):
            outputs = model(images)
            loss = criterion(outputs, labels)
            if is_training:
                loss.backward()
                optimizer.step()

        running_loss += loss.item() * images.size(0)
        batch_predictions = outputs.argmax(dim=1)
        targets.extend(labels.cpu().tolist())
        predictions.extend(batch_predictions.cpu().tolist())
        progress_bar.set_postfix(loss=f"{loss.item():.4f}")

    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_accuracy = accuracy(targets, predictions)
    return {"loss": epoch_loss, "accuracy": epoch_accuracy}


@torch.no_grad()
def evaluate_model(model: nn.Module, dataloader: DataLoader) -> Dict[str, object]:
    """Evaluate the trained model on a held-out dataloader."""
    model.eval()
    targets: List[int] = []
    predictions: List[int] = []

    for images, labels in dataloader:
        images = images.to(DEVICE, non_blocking=True)
        outputs = model(images)
        predicted_labels = outputs.argmax(dim=1).cpu().tolist()
        targets.extend(labels.tolist())
        predictions.extend(predicted_labels)

    return {
        "accuracy": accuracy(targets, predictions),
        "precision": precision(targets, predictions),
        "recall": recall(targets, predictions),
        "f1_score": f1_score(targets, predictions),
        "y_true": targets,
        "y_pred": predictions,
    }


def plot_training_curves(history: Dict[str, List[float]], suffix: str) -> None:
    """Save training and validation loss and accuracy plots."""
    epochs = range(1, len(history["train_loss"]) + 1)

    loss_plot_path = PLOTS_DIR / f"loss_curve_{suffix}.png"
    accuracy_plot_path = PLOTS_DIR / f"accuracy_curve_{suffix}.png"

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], label="Train Loss")
    plt.plot(epochs, history["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Training vs Validation Loss ({suffix.replace('_', ' ').title()})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(loss_plot_path, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_accuracy"], label="Train Accuracy")
    plt.plot(epochs, history["val_accuracy"], label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(f"Training vs Validation Accuracy ({suffix.replace('_', ' ').title()})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(accuracy_plot_path, bbox_inches="tight")
    plt.close()


def plot_gan_comparison(results: Dict[str, object]) -> None:
    """Create a bar plot comparing baseline and GAN-augmented metrics."""
    metrics_to_plot = ["accuracy", "precision", "recall", "f1_score"]
    baseline_values = [results["without_gan"]["metrics"][metric] for metric in metrics_to_plot]
    gan_values = [results["with_gan"]["metrics"][metric] for metric in metrics_to_plot]

    x_positions = np.arange(len(metrics_to_plot))
    bar_width = 0.35

    plt.figure(figsize=(9, 5))
    plt.bar(x_positions - bar_width / 2, baseline_values, width=bar_width, label="Without GAN")
    plt.bar(x_positions + bar_width / 2, gan_values, width=bar_width, label="With GAN")

    plt.xticks(x_positions, [metric.replace("_", " ").title() for metric in metrics_to_plot])
    plt.ylim(0.0, 1.05)
    plt.ylabel("Score")
    plt.title("Classifier Performance: Without GAN vs With GAN")
    plt.legend()

    for index, value in enumerate(baseline_values):
        plt.text(index - bar_width / 2, value + 0.02, f"{value:.3f}", ha="center", va="bottom")

    for index, value in enumerate(gan_values):
        plt.text(index + bar_width / 2, value + 0.02, f"{value:.3f}", ha="center", va="bottom")

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "gan_vs_without_gan_comparison.png", bbox_inches="tight")
    plt.close()


def save_checkpoint(
    model: nn.Module,
    history: Dict[str, List[float]],
    metrics: Dict[str, object],
    test_samples: Sequence[Sample],
    include_gan: bool,
) -> None:
    """Save the best classifier checkpoint and evaluation metadata."""
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "class_names": list(CLASS_NAMES),
        "image_size": IMAGE_SIZE,
        "dropout_rate": DROPOUT_RATE,
        "include_gan": include_gan,
        "history": history,
        "metrics": {
            key: value
            for key, value in metrics.items()
            if key not in {"y_true", "y_pred"}
        },
        "test_samples": [asdict(sample) for sample in test_samples],
    }
    torch.save(checkpoint, MODEL_OUTPUT_PATH)


def train_experiment(
    train_samples: Sequence[Sample],
    val_samples: Sequence[Sample],
    test_samples: Sequence[Sample],
    include_gan: bool,
) -> Dict[str, object]:
    """Train one classifier experiment and return metrics plus history."""
    dataloaders = create_dataloaders(train_samples, val_samples, test_samples)
    model = build_efficientnet_classifier(dropout_rate=DROPOUT_RATE).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-6)

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": [],
    }

    best_state = copy.deepcopy(model.state_dict())
    best_val_loss = float("inf")
    patience_counter = 0

    experiment_name = "with_gan" if include_gan else "without_gan"
    print(f"Starting classifier training: {experiment_name}")
    print(
        f"Train samples: {len(train_samples)} | Val samples: {len(val_samples)} | "
        f"Test samples: {len(test_samples)}"
    )

    for epoch in range(1, EPOCHS + 1):
        train_metrics = run_epoch(model, dataloaders["train"], criterion, optimizer)
        val_metrics = run_epoch(model, dataloaders["val"], criterion, optimizer=None)

        history["train_loss"].append(train_metrics["loss"])
        history["val_loss"].append(val_metrics["loss"])
        history["train_accuracy"].append(train_metrics["accuracy"])
        history["val_accuracy"].append(val_metrics["accuracy"])

        scheduler.step(val_metrics["loss"])
        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"[{experiment_name}] Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss: {train_metrics['loss']:.4f} | Train Acc: {train_metrics['accuracy']:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | Val Acc: {val_metrics['accuracy']:.4f} | "
            f"LR: {current_lr:.6f}"
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= EARLY_STOPPING_PATIENCE:
            print(f"Early stopping triggered for {experiment_name} at epoch {epoch}.")
            break

    model.load_state_dict(best_state)
    test_metrics = evaluate_model(model, dataloaders["test"])
    plot_training_curves(history, experiment_name)

    if include_gan:
        save_checkpoint(model, history, test_metrics, test_samples, include_gan=True)
        plot_confusion_matrix(
            test_metrics["y_true"],
            test_metrics["y_pred"],
            class_names=("Normal", "Cancer"),
            save_path=str(PLOTS_DIR / "confusion_matrix.png"),
        )

    return {
        "history": history,
        "metrics": test_metrics,
        "experiment": experiment_name,
    }


def prepare_experiments() -> Dict[str, object]:
    """Prepare shared real-data splits and optional GAN augmentation."""
    real_samples = build_real_samples()
    generated_normal_samples = build_generated_normal_samples()
    splits = stratified_split(real_samples)

    baseline_train_samples = list(splits["train"])
    gan_train_samples = list(splits["train"]) + generated_normal_samples

    return {
        "baseline_train": baseline_train_samples,
        "gan_train": gan_train_samples,
        "val": splits["val"],
        "test": splits["test"],
        "gan_count": len(generated_normal_samples),
    }


def save_results_summary(results: Dict[str, object]) -> None:
    """Persist a JSON summary of training outcomes."""
    serializable = copy.deepcopy(results)
    for experiment_name in ("without_gan", "with_gan"):
        metrics = serializable[experiment_name]["metrics"]
        metrics.pop("y_true", None)
        metrics.pop("y_pred", None)

    RESULTS_OUTPUT_PATH.write_text(json.dumps(serializable, indent=2), encoding="utf-8")


def main() -> None:
    """Run baseline and GAN-augmented classifier training."""
    set_seed(SEED)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    prepared = prepare_experiments()
    print(f"Using device: {DEVICE}")
    print(f"Generated normal images available: {prepared['gan_count']}")

    baseline_result = train_experiment(
        prepared["baseline_train"],
        prepared["val"],
        prepared["test"],
        include_gan=False,
    )
    gan_result = train_experiment(
        prepared["gan_train"],
        prepared["val"],
        prepared["test"],
        include_gan=True,
    )

    results = {
        "without_gan": baseline_result,
        "with_gan": gan_result,
    }
    save_results_summary(results)
    plot_gan_comparison(results)

    without_gan_accuracy = baseline_result["metrics"]["accuracy"]
    with_gan_accuracy = gan_result["metrics"]["accuracy"]

    print("Final Results:")
    print(f"Accuracy (without GAN): {without_gan_accuracy:.4f}")
    print(f"Accuracy (with GAN): {with_gan_accuracy:.4f}")
    print(f"Accuracy: {gan_result['metrics']['accuracy']:.4f}")
    print(f"Precision: {gan_result['metrics']['precision']:.4f}")
    print(f"Recall: {gan_result['metrics']['recall']:.4f}")
    print(f"F1-score: {gan_result['metrics']['f1_score']:.4f}")


if __name__ == "__main__":
    main()
