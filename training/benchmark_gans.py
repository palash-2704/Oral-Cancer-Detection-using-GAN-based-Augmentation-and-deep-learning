"""Compare baseline, StyleGAN, DCGAN, and CycleGAN augmentation in one pipeline."""

from __future__ import annotations

import argparse
import copy
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
import sys
from typing import Dict, List, Sequence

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
from training.gan_utils import collect_image_paths, compute_directory_metrics
from utils.config import DEVICE
from utils.metrics import accuracy, f1_score, precision, recall


SEED = 42
IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 15
LEARNING_RATE = 1e-4
EARLY_STOPPING_PATIENCE = 4
NUM_WORKERS = 0
DROPOUT_RATE = 0.4
DATASET_ROOT = Path("dataset")
REAL_NORMAL_DIR = DATASET_ROOT / "normal"
DEFAULT_GENERATED_DIRS = {
    "stylegan": Path("data_augmented/stylegan_normal_generated"),
    "dcgan": Path("data_augmented/dcgan_normal_generated"),
    "cyclegan": Path("data_augmented/cyclegan_normal_generated"),
}
RESULTS_PATH = Path("outputs/plots/gan_benchmark_results.json")
PLOT_PATH = Path("outputs/plots/gan_benchmark_classifier_comparison.png")


@dataclass(frozen=True)
class Sample:
    """Simple sample record for image path and binary label."""

    path: str
    label: int
    source: str


class ClassificationDataset(Dataset):
    """Image classification dataset for experiment samples."""

    def __init__(self, samples: Sequence[Sample], transform: transforms.Compose) -> None:
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        image = Image.open(sample.path).convert("RGB")
        return self.transform(image), sample.label


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark multiple GAN augmentations for oral-cancer classification.")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--results-path", type=Path, default=RESULTS_PATH)
    parser.add_argument("--plot-path", type=Path, default=PLOT_PATH)
    parser.add_argument("--stylegan-dir", type=Path, default=DEFAULT_GENERATED_DIRS["stylegan"])
    parser.add_argument("--dcgan-dir", type=Path, default=DEFAULT_GENERATED_DIRS["dcgan"])
    parser.add_argument("--cyclegan-dir", type=Path, default=DEFAULT_GENERATED_DIRS["cyclegan"])
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_real_samples() -> List[Sample]:
    samples: List[Sample] = []
    label_map = {"normal": 0, "cancer": 1}

    for class_name, label in label_map.items():
        for path in collect_image_paths(DATASET_ROOT / class_name):
            samples.append(Sample(path=str(path), label=label, source="real"))

    if not samples:
        raise RuntimeError("No real dataset images found in dataset/.")
    return samples


def build_generated_samples(generated_dir: Path, model_name: str) -> List[Sample]:
    return [
        Sample(path=str(path), label=0, source=model_name)
        for path in collect_image_paths(generated_dir)
    ]


def stratified_split(samples: Sequence[Sample]) -> Dict[str, List[Sample]]:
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
    return {"train": list(train_samples), "val": list(val_samples), "test": list(test_samples)}


def get_transforms() -> Dict[str, transforms.Compose]:
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]
    return {
        "train": transforms.Compose(
            [
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
                transforms.ToTensor(),
                transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
            ]
        ),
        "eval": transforms.Compose(
            [
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
            ]
        ),
    }


def create_dataloaders(
    train_samples: Sequence[Sample],
    val_samples: Sequence[Sample],
    test_samples: Sequence[Sample],
    batch_size: int,
) -> Dict[str, DataLoader]:
    transforms_map = get_transforms()
    datasets = {
        "train": ClassificationDataset(train_samples, transforms_map["train"]),
        "val": ClassificationDataset(val_samples, transforms_map["eval"]),
        "test": ClassificationDataset(test_samples, transforms_map["eval"]),
    }
    return {
        split: DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=NUM_WORKERS,
            pin_memory=torch.cuda.is_available(),
        )
        for split, dataset in datasets.items()
    }


def run_epoch(model: nn.Module, dataloader: DataLoader, criterion: nn.Module, optimizer: Adam | None = None) -> Dict[str, float]:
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
        predicted_labels = outputs.argmax(dim=1)
        targets.extend(labels.cpu().tolist())
        predictions.extend(predicted_labels.cpu().tolist())
        progress_bar.set_postfix(loss=f"{loss.item():.4f}")

    return {
        "loss": running_loss / len(dataloader.dataset),
        "accuracy": accuracy(targets, predictions),
    }


@torch.no_grad()
def evaluate_model(model: nn.Module, dataloader: DataLoader) -> Dict[str, float]:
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
    }


def train_classifier_experiment(
    experiment_name: str,
    train_samples: Sequence[Sample],
    val_samples: Sequence[Sample],
    test_samples: Sequence[Sample],
    epochs: int,
    batch_size: int,
) -> Dict[str, object]:
    dataloaders = create_dataloaders(train_samples, val_samples, test_samples, batch_size)
    model = build_efficientnet_classifier(dropout_rate=DROPOUT_RATE).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-6)

    history = {"train_loss": [], "val_loss": [], "train_accuracy": [], "val_accuracy": []}
    best_state = copy.deepcopy(model.state_dict())
    best_val_loss = float("inf")
    patience_counter = 0

    print(f"Starting classifier training: {experiment_name}")
    print(f"Train samples: {len(train_samples)} | Val samples: {len(val_samples)} | Test samples: {len(test_samples)}")

    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(model, dataloaders["train"], criterion, optimizer)
        val_metrics = run_epoch(model, dataloaders["val"], criterion, optimizer=None)
        history["train_loss"].append(train_metrics["loss"])
        history["val_loss"].append(val_metrics["loss"])
        history["train_accuracy"].append(train_metrics["accuracy"])
        history["val_accuracy"].append(val_metrics["accuracy"])
        scheduler.step(val_metrics["loss"])

        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"[{experiment_name}] Epoch {epoch:02d}/{epochs} | "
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
    metrics = evaluate_model(model, dataloaders["test"])
    return {
        "experiment": experiment_name,
        "history": history,
        "metrics": metrics,
        "train_sample_count": len(train_samples),
        "test_samples": [asdict(sample) for sample in test_samples],
    }


def plot_classifier_comparison(results: Dict[str, object], plot_path: Path) -> None:
    metrics_to_plot = ["accuracy", "precision", "recall", "f1_score"]
    experiment_names = list(results.keys())
    x_positions = np.arange(len(metrics_to_plot))
    bar_width = 0.18

    plt.figure(figsize=(11, 5))
    for index, experiment_name in enumerate(experiment_names):
        values = [results[experiment_name]["metrics"][metric] for metric in metrics_to_plot]
        offsets = x_positions + (index - (len(experiment_names) - 1) / 2) * bar_width
        plt.bar(offsets, values, width=bar_width, label=experiment_name)

    plt.xticks(x_positions, [metric.replace("_", " ").title() for metric in metrics_to_plot])
    plt.ylim(0.0, 1.05)
    plt.ylabel("Score")
    plt.title("Classifier Performance Across GAN Augmentation Strategies")
    plt.legend()
    plt.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(plot_path, bbox_inches="tight")
    plt.close()


def main() -> None:
    args = parse_args()
    set_seed(SEED)

    generated_dirs = {
        "stylegan": args.stylegan_dir,
        "dcgan": args.dcgan_dir,
        "cyclegan": args.cyclegan_dir,
    }

    real_samples = build_real_samples()
    splits = stratified_split(real_samples)
    baseline_train_samples = list(splits["train"])

    results: Dict[str, object] = {}
    results["baseline"] = train_classifier_experiment(
        experiment_name="baseline",
        train_samples=baseline_train_samples,
        val_samples=splits["val"],
        test_samples=splits["test"],
        epochs=args.epochs,
        batch_size=args.batch_size,
    )

    image_quality_metrics: Dict[str, Dict[str, float]] = {}

    for model_name, generated_dir in generated_dirs.items():
        generated_samples = build_generated_samples(generated_dir, model_name)
        if not generated_samples:
            print(f"Skipping {model_name}: no generated images found in {generated_dir}")
            continue

        print(f"Benchmarking augmentation with {model_name}: {len(generated_samples)} generated normal images")
        augmented_train_samples = list(splits["train"]) + generated_samples
        results[model_name] = train_classifier_experiment(
            experiment_name=model_name,
            train_samples=augmented_train_samples,
            val_samples=splits["val"],
            test_samples=splits["test"],
            epochs=args.epochs,
            batch_size=args.batch_size,
        )

        directory_metrics = compute_directory_metrics(generated_dir, REAL_NORMAL_DIR)
        image_quality_metrics[model_name] = {
            "sample_count": directory_metrics.sample_count,
            "diversity_score": directory_metrics.diversity_score,
            "sharpness_score": directory_metrics.sharpness_score,
            "reference_gap": directory_metrics.reference_gap,
        }

    args.results_path.parent.mkdir(parents=True, exist_ok=True)
    serializable_results = copy.deepcopy(results)
    serializable_results["image_quality_metrics"] = image_quality_metrics
    args.results_path.write_text(json.dumps(serializable_results, indent=2), encoding="utf-8")
    plot_classifier_comparison(results, args.plot_path)

    print("Benchmark complete.")
    print(f"Saved JSON report to {args.results_path}")
    print(f"Saved comparison plot to {args.plot_path}")


if __name__ == "__main__":
    main()
