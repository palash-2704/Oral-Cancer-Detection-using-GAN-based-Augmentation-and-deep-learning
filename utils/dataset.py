"""Dataset helpers for loading oral cancer images."""

from pathlib import Path
from typing import Callable, List, Optional, Tuple

from PIL import Image
from torch.utils.data import Dataset


class OralCancerDataset(Dataset):
    """Loads images from normal and cancer folders with binary labels."""

    def __init__(self, root_dir: str, transform: Optional[Callable] = None) -> None:
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.samples: List[Tuple[Path, int]] = []
        self.class_to_label = {"normal": 0, "cancer": 1}
        self._load_samples()

    def _load_samples(self) -> None:
        """Collect all supported image files and assign labels."""
        allowed_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

        for class_name, label in self.class_to_label.items():
            class_dir = self.root_dir / class_name
            if not class_dir.exists():
                continue

            for image_path in sorted(class_dir.iterdir()):
                if image_path.is_file() and image_path.suffix.lower() in allowed_extensions:
                    self.samples.append((image_path, label))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        image_path, label = self.samples[index]

        # Convert every image to RGB so the model always receives 3 channels.
        image = Image.open(image_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, label
