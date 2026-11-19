"""Train paired HALO holograms and replay both on the same frozen imperfect system."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'sail-far-field/code/method'))
sys.path.insert(0, str(ROOT / 'holo-twin'))
from HALO import HALO
from patching import patchify, unpatchify
from src.twin.model import HoloSystem


def normalized(image):
    return image / image.mean().clamp_min(1e-8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', type=Path, default=ROOT / 'examples/target.png')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('steps must be positive')
    torch.set_num_threads(4)
    with Image.open(args.target) as source:
        image = source.convert('L')
    if image.size != (256, 256):
        parser.error('supply a prepared 256 x 256 target for the supplied systems')
    target = torch.tensor(np.asarray(image).copy(), dtype=torch.float32)[None] / 255
    if target.sum() == 0:
        parser.error('target must contain some light')
    args.output.mkdir(parents=True, exist_ok=False)
    image.save(args.output / 'target.png')
    ideal = HoloSystem.load(ROOT / 'examples/system_ideal.pt', device='cpu')
    imperfect = HoloSystem.load(ROOT / 'examples/system_imperfect.pt', device='cpu')
    for system in (ideal, imperfect):
        system.set_unfrozen(default=False)
    tokens = patchify(target, 128)
    y, x = torch.meshgrid(torch.arange(256), torch.arange(256), indexing='ij')
    disk = (x-128).square() + (y-128).square() <= 9
    desired = target[:, disk].sum() / target.sum()
    target_norm = normalized(target)

    def drive_from(model):
        field = unpatchify(model(tokens), 256, 256, 128, C=2)
        phase = torch.atan2(field[:, 1], field[:, 0])
        return torch.remainder(phase, 2 * torch.pi) / (2 * torch.pi)

    metrics = {}
    for arm, system, lr in [('ideal_trained', ideal, 1e-4), ('twin_trained', imperfect, 4e-4)]:
        torch.manual_seed(args.seed)
        halo = HALO(H=256, W=256, p=128, d_model=256, nhead=16, num_layers=4,
                    dim_feedforward=1024, dropout=0, in_channels=1, out_channels=2)
        optimizer = torch.optim.AdamW(halo.parameters(), lr=lr, weight_decay=.01)
        for step in range(args.steps):
            replay = system(drive_from(halo))
            error = (normalized(replay) - target_norm).square()
            if arm == 'ideal_trained':
                loss = error.mean()
            else:
                central_fraction = replay[:, disk].sum() / replay.sum().clamp_min(1e-8)
                loss = error[:, ~disk].mean() + 30 * (central_fraction - desired).square()
            if not torch.isfinite(loss):
                raise ValueError(f'Non-finite loss in {arm} at step {step}')
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            drive = drive_from(halo.eval())
            replay = imperfect(drive)
            error = (normalized(replay) - target_norm).square()
            metrics[arm] = dict(full_mse=float(error.mean()), detail_mse=float(error[:, ~disk].mean()),
                                central_fraction=float(replay[:, disk].sum()/replay.sum()))
            np.savez_compressed(args.output / f'{arm}.npz', drive=drive[0].numpy(), intensity=replay[0].numpy())
            display = (normalized(replay[0]) * target.mean()).clamp(0, 1)
            Image.fromarray((display * 255).round().byte().numpy()).save(args.output / f'{arm}.png')
    report = dict(seed=args.seed, steps_per_arm=args.steps, metrics=metrics)
    (args.output / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
