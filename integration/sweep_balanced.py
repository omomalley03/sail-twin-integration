"""Screen balanced-loss settings and confirm one fixed recipe against paired ideal-trained holograms."""
from pathlib import Path
import argparse
import csv
import json
import numpy as np
import torch
from pytorch_msssim import ssim
from replay import HoloSystem
from train_halo_twin import HALO, patchify, predict, normalize, plt


def run(source, out):
    out.mkdir(parents=True, exist_ok=False)
    cfg = json.loads((source / 'config.json').read_text())
    torch.set_num_threads(cfg['threads'])
    twin = HoloSystem.load(source / 'system_imperfect.pt', device='cpu')
    assert twin.geometry.scale == 1 and all(not p.requires_grad for p in twin.parameters())
    target = torch.from_numpy(np.load(source / 'target_replay.npy'))[None]
    size = cfg['size']
    tokens = patchify(target, size // 2)
    y, x = torch.meshgrid(torch.arange(size), torch.arange(size), indexing='ij')
    disk = (x - size//2).square() + (y - size//2).square() <= 9
    target_norm = normalize(target)
    def fraction(image):
        return image[:, disk].sum() / image.sum().clamp_min(1e-8)
    desired = fraction(target)

    def terms(image):
        error = (normalize(image) - target_norm).square()
        return error[:, ~disk].mean(), fraction(image), error.mean()

    @torch.no_grad()
    def score(image):
        detail, centre, full = terms(image)
        view = (normalize(image) * target.mean()).clamp(0, 1)
        similarity = ssim(view[:, None], target[:, None], data_range=1.)
        return dict(detail=float(detail), centre=float(centre), full=float(full), ssim=float(similarity))

    def train(seed, lr, weight, steps, save=False):
        torch.manual_seed(seed)
        h = HALO(H=size, W=size, p=size//2, **cfg['halo'])
        # Original random initialization shared with the corresponding ideal-trained control.
        h.load_state_dict(torch.load(source / f'seed_{seed}/halo_initial.pt', weights_only=True))
        opt = torch.optim.AdamW(h.parameters(), lr=lr, weight_decay=0.01)
        for step in range(steps):
            _, drive, _ = predict(h, tokens, size)
            detail, centre, _ = terms(twin(drive))
            loss = detail + weight * (centre - desired).square()
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite balanced loss')
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            _, drive, _ = predict(h.eval(), tokens, size)
            image = twin(drive)
            if save:
                np.savez_compressed(out / f'seed_{seed}.npz', drive=drive[0].numpy(), intensity=image[0].numpy())
            result = dict(seed=seed, lr=lr, weight=weight, steps=steps, **score(image))
            print(result, flush=True)
            return result

    def write_csv(name, rows):
        with (out / name).open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    screen = []
    for lr in [0.0001, 0.0004]:
        for weight in [30, 120]:
            screen.append(train(0, lr, weight, 200))
            write_csv('screen.csv', screen)
    # Prefer meeting the 1% central-light target, then minimize detail error.
    best = min(screen, key=lambda r: (r['centre'] > .01, r['detail']))
    print('Locked settings:', best, flush=True)
    rows = []
    fig, axes = plt.subplots(len(cfg['seeds']), 3, figsize=(8, 2.6*len(cfg['seeds'])), layout='constrained')
    for seed in cfg['seeds']:
        result = train(seed, best['lr'], best['weight'], cfg['steps'], save=True)
        with np.load(source / f'seed_{seed}/ideal_trained/imperfect_continuous.npz') as f:
            control = torch.from_numpy(f['intensity'])[None]
        baseline = score(control)
        result.update({f'control_{k}': v for k,v in baseline.items()})
        result['passes'] = result['detail'] < baseline['detail'] and result['ssim'] > baseline['ssim'] and result['centre'] < .01
        rows.append(result)
        write_csv('confirmation.csv', rows)
        replay = torch.from_numpy(np.load(out / f'seed_{seed}.npz')['intensity'])[None]
        for ax, im, title in zip(axes[len(rows)-1], [target, control, replay], ['Target', 'Ideal trained', 'Twin trained']):
            ax.imshow((normalize(im)*target.mean())[0], cmap='gray', vmin=0, vmax=1)
            ax.set_title(f'{title} · seed {seed}')
            ax.axis('off')
        fig.savefig(out / 'comparison.png', dpi=135)
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=Path(__file__).parent/'results/experiment01_main')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    run(args.source, args.output)
