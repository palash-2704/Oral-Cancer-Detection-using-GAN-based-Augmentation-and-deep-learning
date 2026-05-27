"""Train a DCGAN on the normal-image subset for comparison with StyleGAN."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from models.dcgan import Discriminator, Generator, count_parameters
from training.gan_utils import ImageFolderDataset, build_gan_transform, mean, sample_latent
from utils.config import DEVICE


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train DCGAN on the normal oral-image subset.")
    parser.add_argument("--image-dir", type=Path, default=Path("dataset/normal"))
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--latent-dim", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--beta1", type=float, default=0.5)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--sample-dir", type=Path, default=Path("outputs/samples/dcgan"))
    parser.add_argument("--checkpoint-path", type=Path, default=Path("outputs/models/dcgan_generator.pth"))
    return parser.parse_args()


def create_dataloader(args: argparse.Namespace) -> DataLoader:
    dataset = ImageFolderDataset(args.image_dir, build_gan_transform(args.image_size))
    if len(dataset) == 0:
        raise RuntimeError(f"No training images found in {args.image_dir}")

    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=len(dataset) >= args.batch_size,
    )


def save_checkpoint(generator: Generator, epoch: int, args: argparse.Namespace) -> None:
    checkpoint = {
        "model_type": "dcgan",
        "epoch": epoch,
        "latent_dim": args.latent_dim,
        "image_size": args.image_size,
        "generator_state_dict": generator.state_dict(),
    }
    torch.save(checkpoint, args.checkpoint_path)


@torch.no_grad()
def save_samples(generator: Generator, fixed_noise: torch.Tensor, epoch: int, sample_dir: Path) -> None:
    generator.eval()
    samples = generator(fixed_noise).cpu()
    save_image(
        samples,
        sample_dir / f"sample_epoch_{epoch:03d}.png",
        nrow=4,
        normalize=True,
        value_range=(-1, 1),
    )
    generator.train()


def train() -> None:
    args = parse_args()
    args.sample_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    dataloader = create_dataloader(args)
    generator = Generator(latent_dim=args.latent_dim).to(DEVICE)
    discriminator = Discriminator().to(DEVICE)

    optimizer_g = torch.optim.Adam(generator.parameters(), lr=args.lr, betas=(args.beta1, 0.999))
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=args.lr, betas=(args.beta1, 0.999))
    fixed_noise = sample_latent(16, args.latent_dim, DEVICE).view(16, args.latent_dim, 1, 1)

    print(f"Training DCGAN on device: {DEVICE}")
    print(f"Normal training images: {len(dataloader.dataset)}")
    print(f"Generator parameters: {count_parameters(generator):,}")
    print(f"Discriminator parameters: {count_parameters(discriminator):,}")

    for epoch in range(1, args.epochs + 1):
        d_losses = []
        g_losses = []

        progress_bar = tqdm(dataloader, desc=f"DCGAN Epoch {epoch}/{args.epochs}")
        for batch_index, real_images in enumerate(progress_bar, start=1):
            real_images = real_images.to(DEVICE, non_blocking=True)
            batch_size = real_images.size(0)
            real_labels = torch.ones(batch_size, 1, device=DEVICE)
            fake_labels = torch.zeros(batch_size, 1, device=DEVICE)

            optimizer_d.zero_grad(set_to_none=True)
            real_scores = discriminator(real_images)
            d_loss_real = F.binary_cross_entropy_with_logits(real_scores, real_labels)

            noise = sample_latent(batch_size, args.latent_dim, DEVICE).view(batch_size, args.latent_dim, 1, 1)
            fake_images = generator(noise)
            fake_scores = discriminator(fake_images.detach())
            d_loss_fake = F.binary_cross_entropy_with_logits(fake_scores, fake_labels)
            d_loss = d_loss_real + d_loss_fake
            d_loss.backward()
            optimizer_d.step()

            optimizer_g.zero_grad(set_to_none=True)
            fake_scores = discriminator(fake_images)
            g_loss = F.binary_cross_entropy_with_logits(fake_scores, real_labels)
            g_loss.backward()
            optimizer_g.step()

            d_losses.append(d_loss.item())
            g_losses.append(g_loss.item())
            progress_bar.set_postfix(d_loss=f"{d_loss.item():.4f}", g_loss=f"{g_loss.item():.4f}")

            if args.max_batches is not None and batch_index >= args.max_batches:
                break

        print(
            f"Epoch {epoch:03d} | D Loss: {mean(d_losses):.4f} | "
            f"G Loss: {mean(g_losses):.4f}"
        )

        if epoch % args.save_every == 0 or epoch == 1 or epoch == args.epochs:
            save_checkpoint(generator, epoch, args)
            save_samples(generator, fixed_noise, epoch, args.sample_dir)

    print("DCGAN training completed successfully")


if __name__ == "__main__":
    train()
