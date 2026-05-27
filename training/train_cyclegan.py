"""Train a lightweight CycleGAN for cancer-to-normal image translation."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from models.cyclegan import PatchDiscriminator, ResNetGenerator, count_parameters
from training.gan_utils import UnpairedImageDataset, build_gan_transform, mean
from utils.config import DEVICE


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CycleGAN on cancer and normal oral images.")
    parser.add_argument("--normal-dir", type=Path, default=Path("dataset/normal"))
    parser.add_argument("--cancer-dir", type=Path, default=Path("dataset/cancer"))
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lambda-cycle", type=float, default=10.0)
    parser.add_argument("--lambda-identity", type=float, default=5.0)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--sample-dir", type=Path, default=Path("outputs/samples/cyclegan"))
    parser.add_argument("--checkpoint-path", type=Path, default=Path("outputs/models/cyclegan_generators.pth"))
    return parser.parse_args()


def create_dataloader(args: argparse.Namespace) -> DataLoader:
    dataset = UnpairedImageDataset(
        domain_a_dir=args.cancer_dir,
        domain_b_dir=args.normal_dir,
        transform=build_gan_transform(args.image_size),
    )
    if len(dataset.domain_a_paths) == 0 or len(dataset.domain_b_paths) == 0:
        raise RuntimeError("CycleGAN requires both cancer and normal image folders to be non-empty.")

    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def save_checkpoint(
    generator_cancer_to_normal: ResNetGenerator,
    generator_normal_to_cancer: ResNetGenerator,
    epoch: int,
    args: argparse.Namespace,
) -> None:
    checkpoint = {
        "model_type": "cyclegan",
        "epoch": epoch,
        "image_size": args.image_size,
        "generator_cancer_to_normal_state_dict": generator_cancer_to_normal.state_dict(),
        "generator_normal_to_cancer_state_dict": generator_normal_to_cancer.state_dict(),
    }
    torch.save(checkpoint, args.checkpoint_path)


@torch.no_grad()
def save_samples(
    generator_cancer_to_normal: ResNetGenerator,
    fixed_cancer_images: torch.Tensor,
    epoch: int,
    sample_dir: Path,
) -> None:
    generator_cancer_to_normal.eval()
    translated = generator_cancer_to_normal(fixed_cancer_images).cpu()
    save_image(
        translated,
        sample_dir / f"sample_epoch_{epoch:03d}.png",
        nrow=4,
        normalize=True,
        value_range=(-1, 1),
    )
    generator_cancer_to_normal.train()


def discriminator_loss(discriminator: PatchDiscriminator, real_images: torch.Tensor, fake_images: torch.Tensor) -> torch.Tensor:
    """Least-squares discriminator loss."""
    real_predictions = discriminator(real_images)
    fake_predictions = discriminator(fake_images.detach())
    real_loss = torch.mean((real_predictions - 1.0) ** 2)
    fake_loss = torch.mean(fake_predictions**2)
    return 0.5 * (real_loss + fake_loss)


def generator_adversarial_loss(discriminator: PatchDiscriminator, fake_images: torch.Tensor) -> torch.Tensor:
    """Least-squares adversarial loss for a generator."""
    return torch.mean((discriminator(fake_images) - 1.0) ** 2)


def train() -> None:
    args = parse_args()
    args.sample_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    dataloader = create_dataloader(args)
    generator_cancer_to_normal = ResNetGenerator().to(DEVICE)
    generator_normal_to_cancer = ResNetGenerator().to(DEVICE)
    discriminator_normal = PatchDiscriminator().to(DEVICE)
    discriminator_cancer = PatchDiscriminator().to(DEVICE)

    optimizer_generators = torch.optim.Adam(
        list(generator_cancer_to_normal.parameters()) + list(generator_normal_to_cancer.parameters()),
        lr=args.lr,
        betas=(0.5, 0.999),
    )
    optimizer_discriminator_normal = torch.optim.Adam(discriminator_normal.parameters(), lr=args.lr, betas=(0.5, 0.999))
    optimizer_discriminator_cancer = torch.optim.Adam(discriminator_cancer.parameters(), lr=args.lr, betas=(0.5, 0.999))
    cycle_loss = nn.L1Loss()
    identity_loss = nn.L1Loss()

    fixed_cancer_images = next(iter(dataloader))[0][:16].to(DEVICE)

    print(f"Training CycleGAN on device: {DEVICE}")
    print(f"Cancer images: {len(dataloader.dataset.domain_a_paths)}")
    print(f"Normal images: {len(dataloader.dataset.domain_b_paths)}")
    print(f"G(cancer->normal) parameters: {count_parameters(generator_cancer_to_normal):,}")
    print(f"G(normal->cancer) parameters: {count_parameters(generator_normal_to_cancer):,}")

    for epoch in range(1, args.epochs + 1):
        generator_losses = []
        discriminator_normal_losses = []
        discriminator_cancer_losses = []

        progress_bar = tqdm(dataloader, desc=f"CycleGAN Epoch {epoch}/{args.epochs}")
        for batch_index, (cancer_images, normal_images) in enumerate(progress_bar, start=1):
            cancer_images = cancer_images.to(DEVICE, non_blocking=True)
            normal_images = normal_images.to(DEVICE, non_blocking=True)

            optimizer_generators.zero_grad(set_to_none=True)

            translated_normals = generator_cancer_to_normal(cancer_images)
            translated_cancers = generator_normal_to_cancer(normal_images)
            reconstructed_cancers = generator_normal_to_cancer(translated_normals)
            reconstructed_normals = generator_cancer_to_normal(translated_cancers)

            identity_normals = generator_cancer_to_normal(normal_images)
            identity_cancers = generator_normal_to_cancer(cancer_images)

            loss_gan_cancer_to_normal = generator_adversarial_loss(discriminator_normal, translated_normals)
            loss_gan_normal_to_cancer = generator_adversarial_loss(discriminator_cancer, translated_cancers)
            loss_cycle = cycle_loss(reconstructed_cancers, cancer_images) + cycle_loss(reconstructed_normals, normal_images)
            loss_identity = identity_loss(identity_normals, normal_images) + identity_loss(identity_cancers, cancer_images)

            generator_loss = (
                loss_gan_cancer_to_normal
                + loss_gan_normal_to_cancer
                + args.lambda_cycle * loss_cycle
                + args.lambda_identity * loss_identity
            )
            generator_loss.backward()
            optimizer_generators.step()

            optimizer_discriminator_normal.zero_grad(set_to_none=True)
            loss_d_normal = discriminator_loss(discriminator_normal, normal_images, translated_normals)
            loss_d_normal.backward()
            optimizer_discriminator_normal.step()

            optimizer_discriminator_cancer.zero_grad(set_to_none=True)
            loss_d_cancer = discriminator_loss(discriminator_cancer, cancer_images, translated_cancers)
            loss_d_cancer.backward()
            optimizer_discriminator_cancer.step()

            generator_losses.append(generator_loss.item())
            discriminator_normal_losses.append(loss_d_normal.item())
            discriminator_cancer_losses.append(loss_d_cancer.item())
            progress_bar.set_postfix(
                g_loss=f"{generator_loss.item():.4f}",
                d_n=f"{loss_d_normal.item():.4f}",
                d_c=f"{loss_d_cancer.item():.4f}",
            )

            if args.max_batches is not None and batch_index >= args.max_batches:
                break

        print(
            f"Epoch {epoch:03d} | G Loss: {mean(generator_losses):.4f} | "
            f"D Normal: {mean(discriminator_normal_losses):.4f} | "
            f"D Cancer: {mean(discriminator_cancer_losses):.4f}"
        )

        if epoch % args.save_every == 0 or epoch == 1 or epoch == args.epochs:
            save_checkpoint(generator_cancer_to_normal, generator_normal_to_cancer, epoch, args)
            save_samples(generator_cancer_to_normal, fixed_cancer_images, epoch, args.sample_dir)

    print("CycleGAN training completed successfully")


if __name__ == "__main__":
    train()
