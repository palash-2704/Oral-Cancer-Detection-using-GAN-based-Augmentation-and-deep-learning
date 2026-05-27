"""Train a simplified StyleGAN on the normal oral cancer image subset."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from PIL import Image
from torch.nn import functional as F
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.utils import save_image
from tqdm import tqdm

from models.stylegan import Discriminator, Generator, count_parameters
from utils.config import DEVICE


IMAGE_SIZE = 128
BATCH_SIZE = 8
LATENT_DIM = 128
EPOCHS = 120
LEARNING_RATE = 1e-4
R1_GAMMA = 10.0
R1_EVERY_N_STEPS = 16
GRAD_CLIP_NORM = 1.0
SAVE_EVERY = 10
NUM_WORKERS = 0
STYLE_MIXING_PROB = 0.3
EMA_DECAY = 0.995
REAL_LABEL_SMOOTHING = 0.9
FAKE_LABEL_SMOOTHING = 0.0
COLLAPSE_STD_THRESHOLD = 0.05

NORMAL_DATASET_DIR = Path("dataset/normal")
MODEL_OUTPUT_PATH = Path("outputs/models/stylegan_generator.pth")
SAMPLE_OUTPUT_DIR = Path("outputs/samples")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments while keeping existing defaults intact."""
    parser = argparse.ArgumentParser(description="Train StyleGAN on the normal oral-image subset.")
    parser.add_argument("--image-dir", type=Path, default=NORMAL_DATASET_DIR)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--latent-dim", type=int, default=LATENT_DIM)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--sample-dir", type=Path, default=SAMPLE_OUTPUT_DIR)
    parser.add_argument("--checkpoint-path", type=Path, default=MODEL_OUTPUT_PATH)
    parser.add_argument("--save-every", type=int, default=SAVE_EVERY)
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--max-batches", type=int, default=None)
    return parser.parse_args()


class NormalImageDataset(Dataset):
    """Load only normal images for minority-class augmentation."""

    def __init__(self, image_dir: Path, transform: transforms.Compose) -> None:
        self.image_dir = image_dir
        self.transform = transform
        self.image_paths = sorted(
            [
                path
                for path in image_dir.rglob("*")
                if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
            ]
        )

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        image = Image.open(self.image_paths[index]).convert("RGB")
        return self.transform(image)


def get_transform() -> transforms.Compose:
    """Create the preprocessing pipeline for StyleGAN training."""
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3),
        ]
    )


def sample_latent(batch_size: int, latent_dim: int, device: str) -> torch.Tensor:
    """Sample latent vectors from a standard normal distribution."""
    return torch.randn(batch_size, latent_dim, device=device)


def discriminator_loss(real_scores: torch.Tensor, fake_scores: torch.Tensor) -> torch.Tensor:
    """Non-saturating discriminator loss in logit form."""
    real_targets = torch.full_like(real_scores, REAL_LABEL_SMOOTHING)
    fake_targets = torch.full_like(fake_scores, FAKE_LABEL_SMOOTHING)
    real_loss = F.binary_cross_entropy_with_logits(real_scores, real_targets)
    fake_loss = F.binary_cross_entropy_with_logits(fake_scores, fake_targets)
    return real_loss + fake_loss


def generator_loss(fake_scores: torch.Tensor) -> torch.Tensor:
    """Non-saturating generator loss in logit form."""
    return F.binary_cross_entropy_with_logits(fake_scores, torch.ones_like(fake_scores))


def compute_r1_penalty(discriminator: Discriminator, real_images: torch.Tensor) -> torch.Tensor:
    """Compute the R1 gradient penalty on real images."""
    real_images = real_images.detach().requires_grad_(True)
    real_scores = discriminator(real_images)
    gradients = torch.autograd.grad(
        outputs=real_scores.sum(),
        inputs=real_images,
        create_graph=True,
    )[0]
    gradients = gradients.view(gradients.size(0), -1)
    return gradients.pow(2).sum(dim=1).mean()


@torch.no_grad()
def update_ema(target_model: Generator, source_model: Generator, decay: float) -> None:
    """Track an exponential moving average generator for cleaner samples."""
    source_state = source_model.state_dict()
    target_state = target_model.state_dict()

    for name, parameter in target_state.items():
        parameter.copy_(parameter.lerp(source_state[name], 1.0 - decay))


def maybe_get_mixing_latent(batch_size: int, latent_dim: int, device: str) -> torch.Tensor | None:
    """Sample a second latent for style mixing during training."""
    if torch.rand(1).item() < STYLE_MIXING_PROB:
        return sample_latent(batch_size=batch_size, latent_dim=latent_dim, device=device)
    return None


def measure_batch_diversity(images: torch.Tensor) -> float:
    """Estimate sample diversity to flag possible mode collapse."""
    return images.detach().float().std(dim=0).mean().item()


@torch.no_grad()
def save_sample_grid(generator: Generator, fixed_noise: torch.Tensor, epoch: int, output_dir: Path) -> None:
    """Save a grid of generated samples for visual monitoring."""
    generator.eval()
    samples = generator(fixed_noise, truncation_psi=0.7).cpu()
    save_image(
        samples,
        output_dir / f"sample_epoch_{epoch:03d}.png",
        nrow=4,
        normalize=True,
        value_range=(-1, 1),
    )
    generator.train()


def save_generator_checkpoint(generator: Generator, epoch: int, output_path: Path, latent_dim: int, image_size: int) -> None:
    """Persist the generator weights and key metadata."""
    checkpoint = {
        "model_type": "stylegan",
        "epoch": epoch,
        "latent_dim": latent_dim,
        "image_size": image_size,
        "generator_state_dict": generator.state_dict(),
        "w_avg": generator.mapping.w_avg.detach().cpu(),
    }
    torch.save(checkpoint, output_path)


def create_dataloader(image_dir: Path, image_size: int, batch_size: int, num_workers: int) -> DataLoader:
    """Create a DataLoader for the normal-only training subset."""
    global IMAGE_SIZE
    IMAGE_SIZE = image_size
    dataset = NormalImageDataset(image_dir, transform=get_transform())
    if len(dataset) == 0:
        raise RuntimeError(f"No training images found in {image_dir}.")

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=len(dataset) >= batch_size,
    )


def train() -> None:
    """Run the simplified StyleGAN training loop."""
    args = parse_args()
    args.sample_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    dataloader = create_dataloader(args.image_dir, args.image_size, args.batch_size, args.num_workers)
    generator = Generator(z_dim=args.latent_dim, w_dim=args.latent_dim).to(DEVICE)
    generator_ema = Generator(z_dim=args.latent_dim, w_dim=args.latent_dim).to(DEVICE)
    discriminator = Discriminator().to(DEVICE)
    generator_ema.load_state_dict(generator.state_dict())
    generator_ema.eval()

    generator_optimizer = torch.optim.Adam(
        generator.parameters(),
        lr=args.lr,
        betas=(0.0, 0.99),
    )
    discriminator_optimizer = torch.optim.Adam(
        discriminator.parameters(),
        lr=args.lr,
        betas=(0.0, 0.99),
    )
    generator_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        generator_optimizer,
        mode="min",
        factor=0.5,
        patience=8,
        min_lr=2e-5,
    )
    discriminator_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        discriminator_optimizer,
        mode="min",
        factor=0.5,
        patience=8,
        min_lr=2e-5,
    )

    fixed_noise = sample_latent(batch_size=16, latent_dim=args.latent_dim, device=DEVICE)
    global_step = 0

    print(f"Training on device: {DEVICE}")
    print(f"Normal training images: {len(dataloader.dataset)}")
    print(f"Generator parameters: {count_parameters(generator):,}")
    print(f"Discriminator parameters: {count_parameters(discriminator):,}")

    for epoch in range(1, args.epochs + 1):
        epoch_g_loss = 0.0
        epoch_d_loss = 0.0
        diversity_scores = []

        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}/{args.epochs}")
        for batch_index, real_images in enumerate(progress_bar, start=1):
            real_images = real_images.to(DEVICE, non_blocking=True)
            batch_size = real_images.size(0)
            latent_vectors = sample_latent(batch_size=batch_size, latent_dim=args.latent_dim, device=DEVICE)
            mixing_latent = maybe_get_mixing_latent(batch_size=batch_size, latent_dim=args.latent_dim, device=DEVICE)

            discriminator_optimizer.zero_grad(set_to_none=True)

            with torch.no_grad():
                fake_images = generator(latent_vectors, z_mix=mixing_latent)

            real_scores = discriminator(real_images)
            fake_scores = discriminator(fake_images)
            d_loss = discriminator_loss(real_scores, fake_scores)

            if global_step % R1_EVERY_N_STEPS == 0:
                r1_penalty = compute_r1_penalty(discriminator, real_images)
                d_loss = d_loss + (R1_GAMMA * 0.5 * r1_penalty)

            d_loss.backward()
            clip_grad_norm_(discriminator.parameters(), max_norm=GRAD_CLIP_NORM)
            discriminator_optimizer.step()

            generator_optimizer.zero_grad(set_to_none=True)
            latent_vectors = sample_latent(batch_size=batch_size, latent_dim=args.latent_dim, device=DEVICE)
            mixing_latent = maybe_get_mixing_latent(batch_size=batch_size, latent_dim=args.latent_dim, device=DEVICE)
            fake_images = generator(
                latent_vectors,
                z_mix=mixing_latent,
                update_w_avg=True,
            )
            fake_scores = discriminator(fake_images)
            g_loss = generator_loss(fake_scores)
            g_loss.backward()
            clip_grad_norm_(generator.parameters(), max_norm=GRAD_CLIP_NORM)
            generator_optimizer.step()
            update_ema(generator_ema, generator, EMA_DECAY)

            epoch_d_loss += d_loss.item()
            epoch_g_loss += g_loss.item()
            diversity_scores.append(measure_batch_diversity(fake_images))
            global_step += 1

            progress_bar.set_postfix(
                d_loss=f"{d_loss.item():.4f}",
                g_loss=f"{g_loss.item():.4f}",
                div=f"{diversity_scores[-1]:.4f}",
            )

            if args.max_batches is not None and batch_index >= args.max_batches:
                break

        average_d_loss = epoch_d_loss / len(dataloader)
        average_g_loss = epoch_g_loss / len(dataloader)
        average_diversity = mean(diversity_scores) if diversity_scores else 0.0
        generator_scheduler.step(average_g_loss)
        discriminator_scheduler.step(average_d_loss)

        current_generator_lr = generator_optimizer.param_groups[0]["lr"]
        current_discriminator_lr = discriminator_optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:03d} | D Loss: {average_d_loss:.4f} | "
            f"G Loss: {average_g_loss:.4f} | Diversity: {average_diversity:.4f} | "
            f"LR G/D: {current_generator_lr:.6f}/{current_discriminator_lr:.6f}"
        )

        if average_diversity < COLLAPSE_STD_THRESHOLD:
            print(
                "Warning: low generated-image diversity detected. "
                "Potential mode collapse; training is keeping style mixing and EMA active."
            )

        if epoch % args.save_every == 0 or epoch == 1 or epoch == args.epochs:
            save_generator_checkpoint(generator_ema, epoch, args.checkpoint_path, args.latent_dim, args.image_size)
            save_sample_grid(generator_ema, fixed_noise, epoch, args.sample_dir)

    print("StyleGAN training completed successfully")


if __name__ == "__main__":
    train()
