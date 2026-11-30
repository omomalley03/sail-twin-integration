"""Train HALO on an image using simulated diffraction and export its phase."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from HALO import HALO
from patching import patchify, unpatchify
from physics import hologram_intensity_from_phase
from stats_torch import normalize_intensity_sum


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, default=Path("output/hologram"))
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--patch", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    patch = args.patch if args.patch is not None else args.size // 2
    if args.size < 2 or patch < 1 or args.size % patch:
        parser.error("size must be at least 2 and divisible by a positive patch size")
    if args.epochs < 1 or not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("epochs and learning rate must be positive")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("output must be a new or empty directory; choose another --output")

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; use --device cpu")
    try:
        with Image.open(args.image) as source:
            # Keep proportions and the entire image; pad with black to a square.
            image = ImageOps.pad(
                ImageOps.exif_transpose(source).convert("L"),
                (args.size, args.size), method=Image.Resampling.LANCZOS, color=0,
            )
    except (OSError, ValueError) as exc:
        parser.error(f"cannot read image: {exc}")
    target_np = np.asarray(image, dtype=np.float32) / 255.0
    if target_np.sum() == 0:
        parser.error("the target must contain some nonzero brightness")

    torch.manual_seed(args.seed)
    target = torch.from_numpy(target_np).unsqueeze(0).to(device)

    def normalize(intensity):
        return normalize_intensity_sum(intensity) * args.size ** 2

    target_norm = normalize(target)
    tokens = patchify(target, patch)
    model = HALO(
        H=args.size, W=args.size, p=patch, d_model=256, nhead=16,
        num_layers=4, dim_feedforward=1024, in_channels=1,
        out_channels=2, output_mode="patch",
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    def predict():
        field = unpatchify(model(tokens), args.size, args.size, patch, C=2)
        phase = torch.atan2(field[:, 1], field[:, 0])
        intensity = normalize(hologram_intensity_from_phase(phase))
        return phase, intensity

    print(f"Device: {device}; grid: {args.size}x{args.size}; "
          f"tokens: {(args.size // patch) ** 2}; steps: {args.epochs}", flush=True)
    history = []
    model.train()
    for step in range(args.epochs):
        optimizer.zero_grad()
        _, intensity = predict()
        loss = (intensity - target_norm).square().mean()
        if not torch.isfinite(loss):
            raise RuntimeError("Training produced a non-finite loss; try a lower --lr")
        loss.backward()
        optimizer.step()
        history.append(loss.item())
        if step % max(1, args.epochs // 10) == 0 or step == args.epochs - 1:
            print(f"Step {step + 1:5d}: MSE {loss.item():.6f}", flush=True)

    model.eval()
    with torch.no_grad():
        phase, intensity = predict()
        final_loss = (intensity - target_norm).square().mean().item()
        phase_np = phase[0].cpu().numpy()
        recon = intensity[0].cpu().numpy() * target_np.mean()

    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / "phase_radians.npy", phase_np)
    np.save(args.output / "reconstruction.npy", recon)
    np.savetxt(args.output / "loss.csv", np.column_stack(
        (np.arange(1, args.epochs + 1), history)), delimiter=",",
        header="step,mse_before_update", comments="")
    image.save(args.output / "target.png")
    Image.fromarray(np.round((phase_np + np.pi) / (2 * np.pi) * 255)
                    .clip(0, 255).astype(np.uint8)).save(args.output / "phase.png")
    Image.fromarray(np.round(np.clip(recon, 0, 1) * 255)
                    .astype(np.uint8)).save(args.output / "reconstruction.png")
    print(f"Final MSE: {final_loss:.6f}\nSaved results to {args.output.resolve()}")


if __name__ == "__main__":
    main()
