"""Clean the oral cancer image dataset for deep learning workflows."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Dict, Iterable, List

import cv2
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm


DATASET_ROOT = Path("dataset")
CLASS_FOLDERS = ("normal", "cancer")
MIN_IMAGE_SIZE = 100
TARGET_SIZE = (256, 256)
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def iter_image_files(folder: Path) -> Iterable[Path]:
    """Yield supported image files from a folder recursively."""
    for path in folder.rglob("*"):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            yield path


def safe_delete(file_path: Path) -> bool:
    """Delete a file while safely handling filesystem errors."""
    try:
        file_path.unlink()
        return True
    except OSError as error:
        print(f"Could not delete {file_path}: {error}")
        return False


def compute_file_hash(file_path: Path) -> str:
    """Compute an MD5 hash for duplicate detection."""
    digest = hashlib.md5()
    with file_path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_valid_with_opencv(file_path: Path) -> bool:
    """Use OpenCV as a secondary verification that the file is readable."""
    image = cv2.imread(str(file_path))
    return image is not None


def process_image(file_path: Path) -> str:
    """
    Validate, convert, resize, and overwrite an image.

    Returns a status string describing the processing result.
    """
    try:
        with Image.open(file_path) as image:
            image.load()

            if image.width < MIN_IMAGE_SIZE or image.height < MIN_IMAGE_SIZE:
                safe_delete(file_path)
                return "small_removed"

            # Standardize every image to RGB JPEG for downstream training.
            processed_image = image.convert("RGB").resize(TARGET_SIZE, Image.Resampling.LANCZOS)

        target_path = file_path.with_suffix(".jpg")
        processed_image.save(target_path, format="JPEG", quality=95)

        if target_path != file_path and file_path.exists():
            safe_delete(file_path)

        return "kept"
    except (UnidentifiedImageError, OSError, ValueError):
        if not is_valid_with_opencv(file_path):
            safe_delete(file_path)
            return "corrupted_removed"
        return "kept"


def remove_duplicates(folder: Path) -> int:
    """Delete duplicate files within a class folder based on file hash."""
    seen_hashes: Dict[str, Path] = {}
    duplicates_removed = 0

    for file_path in tqdm(list(iter_image_files(folder)), desc=f"Deduplicating {folder.name}"):
        try:
            file_hash = compute_file_hash(file_path)
        except OSError:
            continue

        if file_hash in seen_hashes:
            if safe_delete(file_path):
                duplicates_removed += 1
        else:
            seen_hashes[file_hash] = file_path

    return duplicates_removed


def rename_images(folder: Path, prefix: str) -> None:
    """Rename images to a consistent sequential JPG naming scheme."""
    image_files: List[Path] = sorted(iter_image_files(folder))

    temp_paths: List[Path] = []
    for index, file_path in enumerate(image_files, start=1):
        temp_path = folder / f"__tmp__{prefix}_{index:03d}.jpg"
        os.replace(file_path, temp_path)
        temp_paths.append(temp_path)

    for index, temp_path in enumerate(temp_paths, start=1):
        final_path = folder / f"{prefix}_{index:03d}.jpg"
        os.replace(temp_path, final_path)


def analyze_class_distribution() -> Dict[str, int]:
    """Count the number of cleaned images available in each class folder."""
    distribution: Dict[str, int] = {}

    for class_name in CLASS_FOLDERS:
        folder = DATASET_ROOT / class_name
        distribution[class_name] = len(list(iter_image_files(folder))) if folder.exists() else 0

    return distribution


def clean_class_folder(folder: Path) -> Dict[str, int]:
    """Clean all images in a class folder and return per-class stats."""
    stats = {
        "corrupted_removed": 0,
        "small_removed": 0,
        "duplicates_removed": 0,
        "final_count": 0,
    }

    image_files = list(iter_image_files(folder))
    for file_path in tqdm(image_files, desc=f"Cleaning {folder.name}"):
        status = process_image(file_path)

        if status == "small_removed":
            stats["small_removed"] += 1
        elif status == "corrupted_removed":
            stats["corrupted_removed"] += 1

    stats["duplicates_removed"] = remove_duplicates(folder)
    rename_images(folder, folder.name)
    stats["final_count"] = len(list(iter_image_files(folder)))
    return stats


def main() -> None:
    """Run the dataset cleaning pipeline."""
    total_corrupted_removed = 0
    total_duplicates_removed = 0
    total_final_count = 0

    for class_name in CLASS_FOLDERS:
        folder = DATASET_ROOT / class_name
        if not folder.exists():
            print(f"Skipping missing folder: {folder}")
            continue

        stats = clean_class_folder(folder)
        total_corrupted_removed += stats["corrupted_removed"] + stats["small_removed"]
        total_duplicates_removed += stats["duplicates_removed"]
        total_final_count += stats["final_count"]

    class_distribution = analyze_class_distribution()

    print(f"Corrupted or invalid images removed: {total_corrupted_removed}")
    print(f"Duplicate images removed: {total_duplicates_removed}")
    print(f"Final dataset count: {total_final_count}")
    print("Class distribution after cleaning:")
    for class_name in CLASS_FOLDERS:
        class_count = class_distribution.get(class_name, 0)
        percentage = (class_count / total_final_count * 100) if total_final_count else 0.0
        print(f"  {class_name}: {class_count} images ({percentage:.2f}%)")
    print("Dataset cleaned successfully and ready for training.")


if __name__ == "__main__":
    main()
