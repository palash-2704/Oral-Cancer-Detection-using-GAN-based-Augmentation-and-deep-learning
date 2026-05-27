"""Shared datasets, transforms, and metrics for GAN experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


VALID_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def collect_image_paths(folder: Path) -> List[Path]:
    """Collect supported image files recursively from a folder."""
    if not folder.exists():
        return []

    return sorted(
        [
            path
            for path in folder.rglob("*")
            if path.is_file() and path.suffix.lower() in VALID_IMAGE_EXTENSIONS
        ]
    )


class ImageFolderDataset(Dataset):
    """Simple image dataset backed by a folder tree."""

    def __init__(self, image_dir: Path, transform: transforms.Compose) -> None:
        self.image_dir = image_dir
        self.transform = transform
        self.image_paths = collect_image_paths(image_dir)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int):
        image = Image.open(self.image_paths[index]).convert("RGB")
        return self.transform(image)


class UnpairedImageDataset(Dataset):
    """Yield unpaired samples from two different domains."""

    def __init__(self, domain_a_dir: Path, domain_b_dir: Path, transform: transforms.Compose) -> None:
        self.domain_a_paths = collect_image_paths(domain_a_dir)
        self.domain_b_paths = collect_image_paths(domain_b_dir)
        self.transform = transform

    def __len__(self) -> int:
        return max(len(self.domain_a_paths), len(self.domain_b_paths))

    def __getitem__(self, index: int):
        image_a = Image.open(self.domain_a_paths[index % len(self.domain_a_paths)]).convert("RGB")
        image_b = Image.open(self.domain_b_paths[index % len(self.domain_b_paths)]).convert("RGB")
        return self.transform(image_a), self.transform(image_b)


def build_gan_transform(image_size: int) -> transforms.Compose:
    """Shared GAN preprocessing to scale images into [-1, 1]."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3),
        ]
    )


def sample_latent(batch_size: int, latent_dim: int, device: str) -> torch.Tensor:
    """Sample standard-normal latent vectors."""
    return torch.randn(batch_size, latent_dim, device=device)


@dataclass(frozen=True)
class DirectoryMetrics:
    """Compact metrics for generated-image directory comparison."""

    sample_count: int
    diversity_score: float
    sharpness_score: float
    reference_gap: float


def _load_metric_arrays(image_paths: Sequence[Path], image_size: int = 64) -> np.ndarray:
    """Load images as flattened float arrays for inexpensive distribution checks."""
    arrays = []
    for path in image_paths:
        image = Image.open(path).convert("RGB").resize((image_size, image_size))
        arrays.append(np.asarray(image, dtype=np.float32) / 255.0)

    if not arrays:
        return np.empty((0, image_size, image_size, 3), dtype=np.float32)
    return np.stack(arrays, axis=0)


def _pairwise_sample_distances(flattened: np.ndarray) -> np.ndarray:
    """Compute pairwise L2 distances in a vectorized way."""
    if len(flattened) < 2:
        return np.empty((0,), dtype=np.float32)

    squared_norms = np.sum(flattened**2, axis=1, keepdims=True)
    distances = squared_norms + squared_norms.T - 2.0 * flattened @ flattened.T
    distances = np.maximum(distances, 0.0)
    upper_triangle = np.triu_indices(len(flattened), k=1)
    return np.sqrt(distances[upper_triangle])


def compute_directory_metrics(
    generated_dir: Path,
    reference_dir: Path,
    limit: int = 200,
) -> DirectoryMetrics:
    """Compute lightweight comparison metrics between generated and real images.

    These are intentionally simple surrogate metrics rather than FID. They are useful
    for consistent internal benchmarking when heavyweight pretrained feature models
    are unavailable in the environment.
    """

    generated_paths = collect_image_paths(generated_dir)[:limit]
    reference_paths = collect_image_paths(reference_dir)[:limit]
    generated_arrays = _load_metric_arrays(generated_paths)
    reference_arrays = _load_metric_arrays(reference_paths)

    if len(generated_arrays) == 0:
        return DirectoryMetrics(sample_count=0, diversity_score=0.0, sharpness_score=0.0, reference_gap=0.0)

    generated_flat = generated_arrays.reshape(len(generated_arrays), -1)
    reference_flat = reference_arrays.reshape(len(reference_arrays), -1) if len(reference_arrays) else np.empty((0, generated_flat.shape[1]))

    pairwise_distances = _pairwise_sample_distances(generated_flat)
    diversity_score = float(pairwise_distances.mean()) if pairwise_distances.size else 0.0

    sharpness_values = []
    for image_array in generated_arrays:
        gray = cv2.cvtColor((image_array * 255.0).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        sharpness_values.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
    sharpness_score = float(np.mean(sharpness_values)) if sharpness_values else 0.0

    if len(reference_flat):
        reference_mean = reference_flat.mean(axis=0)
        reference_gap = float(np.linalg.norm(generated_flat.mean(axis=0) - reference_mean))
    else:
        reference_gap = 0.0

    return DirectoryMetrics(
        sample_count=len(generated_paths),
        diversity_score=diversity_score,
        sharpness_score=sharpness_score,
        reference_gap=reference_gap,
    )


def cycle_through_paths(image_paths: Sequence[Path], target_count: int) -> List[Path]:
    """Repeat a path list until a target length is reached."""
    if not image_paths:
        return []
    return [image_paths[index % len(image_paths)] for index in range(target_count)]


def mean(values: Iterable[float]) -> float:
    """Stable mean helper for possibly empty iterables."""
    values = list(values)
    return float(sum(values) / len(values)) if values else 0.0
