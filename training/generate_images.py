"""Generate synthetic normal images from StyleGAN, DCGAN, or CycleGAN checkpoints."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from PIL import Image
from torchvision.utils import save_image
from tqdm import tqdm

from models.dcgan import Generator as DCGANGenerator
from models.cyclegan import ResNetGenerator
from models.stylegan import Generator as StyleGANGenerator
from training.gan_utils import build_gan_transform, collect_image_paths, cycle_through_paths
from utils.config import DEVICE


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic normal images from a trained GAN.")
    parser.add_argument("--model-type", choices=("stylegan", "dcgan", "cyclegan"), default="stylegan")
    parser.add_argument("--model-path", type=Path, default=Path("outputs/models/stylegan_generator.pth"))
    parser.add_argument("--output-dir", type=Path, default=Path("data_augmented/normal_generated"))
    parser.add_argument("--target-count", type=int, default=650)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--latent-dim", type=int, default=None)
    parser.add_argument("--truncation-psi", type=float, default=0.7)
    parser.add_argument("--source-dir", type=Path, default=Path("dataset/cancer"))
    return parser.parse_args()


def load_stylegan_generator(checkpoint: dict, device: str) -> StyleGANGenerator:
    latent_dim = checkpoint.get("latent_dim", 128)
    generator = StyleGANGenerator(z_dim=latent_dim, w_dim=latent_dim).to(device)
    generator.load_state_dict(checkpoint["generator_state_dict"])
    if "w_avg" in checkpoint:
        generator.mapping.w_avg.copy_(checkpoint["w_avg"].to(device))
    generator.eval()
    return generator


def load_dcgan_generator(checkpoint: dict, device: str) -> DCGANGenerator:
    latent_dim = checkpoint.get("latent_dim", 100)
    generator = DCGANGenerator(latent_dim=latent_dim).to(device)
    generator.load_state_dict(checkpoint["generator_state_dict"])
    generator.eval()
    return generator


def load_cyclegan_generator(checkpoint: dict, device: str) -> ResNetGenerator:
    generator = ResNetGenerator().to(device)
    generator.load_state_dict(checkpoint["generator_cancer_to_normal_state_dict"])
    generator.eval()
    return generator


@torch.no_grad()
def generate_from_latent_model(
    model_type: str,
    checkpoint: dict,
    args: argparse.Namespace,
) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if model_type == "stylegan":
        generator = load_stylegan_generator(checkpoint, DEVICE)
        latent_dim = args.latent_dim or checkpoint.get("latent_dim", 128)
    else:
        generator = load_dcgan_generator(checkpoint, DEVICE)
        latent_dim = args.latent_dim or checkpoint.get("latent_dim", 100)

    saved_images = 0
    progress_bar = tqdm(total=args.target_count, desc=f"Generating {model_type} images")

    while saved_images < args.target_count:
        current_batch_size = min(args.batch_size, args.target_count - saved_images)
        latent_vectors = torch.randn(current_batch_size, latent_dim, device=DEVICE)
        if model_type == "dcgan":
            generated_batch = generator(latent_vectors.view(current_batch_size, latent_dim, 1, 1)).cpu()
        else:
            generated_batch = generator(latent_vectors, truncation_psi=args.truncation_psi).cpu()

        for image_tensor in generated_batch:
            output_path = args.output_dir / f"normal_generated_{saved_images + 1:03d}.jpg"
            save_image(image_tensor, output_path, normalize=True, value_range=(-1, 1))
            saved_images += 1
            progress_bar.update(1)

    progress_bar.close()
    print(f"Generated {saved_images} synthetic normal images in {args.output_dir}.")


@torch.no_grad()
def generate_from_cyclegan(checkpoint: dict, args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    generator = load_cyclegan_generator(checkpoint, DEVICE)
    image_size = checkpoint.get("image_size", 128)
    transform = build_gan_transform(image_size)

    source_paths = cycle_through_paths(collect_image_paths(args.source_dir), args.target_count)
    if not source_paths:
        raise RuntimeError(f"No source images found in {args.source_dir} for CycleGAN translation.")

    progress_bar = tqdm(total=len(source_paths), desc="Translating cancer images to normal")
    for index in range(0, len(source_paths), args.batch_size):
        batch_paths = source_paths[index : index + args.batch_size]
        batch_tensors = [transform(Image.open(path).convert("RGB")) for path in batch_paths]
        batch = torch.stack(batch_tensors, dim=0).to(DEVICE)
        translated = generator(batch).cpu()

        for offset, image_tensor in enumerate(translated, start=1):
            output_index = index + offset
            output_path = args.output_dir / f"normal_generated_{output_index:03d}.jpg"
            save_image(image_tensor, output_path, normalize=True, value_range=(-1, 1))
            progress_bar.update(1)

    progress_bar.close()
    print(f"Generated {len(source_paths)} translated normal images in {args.output_dir}.")


def main() -> None:
    args = parse_args()
    if not args.model_path.exists():
        raise FileNotFoundError(f"Generator checkpoint not found: {args.model_path}")

    checkpoint = torch.load(args.model_path, map_location=DEVICE)
    model_type = checkpoint.get("model_type", args.model_type)

    if model_type == "cyclegan":
        generate_from_cyclegan(checkpoint, args)
    else:
        generate_from_latent_model(model_type, checkpoint, args)


if __name__ == "__main__":
    main()
