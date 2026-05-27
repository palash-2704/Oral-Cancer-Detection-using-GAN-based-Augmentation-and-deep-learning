"""Entry point for the oral cancer StyleGAN project scaffold."""

from collections import Counter

from utils.augmentations import train_transforms
from utils.config import DATA_PATH, DEVICE
from utils.dataset import OralCancerDataset


def main() -> None:
    """Load the dataset and print a quick project summary."""
    dataset = OralCancerDataset(root_dir=DATA_PATH, transform=train_transforms)
    label_counts = Counter(label for _, label in dataset.samples)

    normal_count = label_counts.get(0, 0)
    cancer_count = label_counts.get(1, 0)

    print(f"Using device: {DEVICE}")
    print(f"Total normal images: {normal_count}")
    print(f"Total cancer images: {cancer_count}")
    print(f"Total images found: {len(dataset)}")


if __name__ == "__main__":
    main()
