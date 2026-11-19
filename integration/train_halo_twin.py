"""Paired single-image HALO optimization through frozen scale-1 HoloSystems."""
from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

from replay import ROOT, OpticsGeometry, build_system, phase_to_drive
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(ROOT / 'sail-far-field/code/method'))
from HALO import HALO
from patching import patchify, unpatchify


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def normalize(x):
    return x / x.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-8)


def mse(pred, target):
    return (normalize(pred) - normalize(target)).square().mean()


def predict(halo, tokens, size):
    channels = unpatchify(halo(tokens), size, size, size // 2, C=2)
    phase = torch.atan2(channels[:, 1], channels[:, 0])
    return phase, phase_to_drive(phase), channels.square().sum(dim=1).sqrt().min()


def snapshot(system):
    return {n: p.detach().clone() for n, p in system.named_parameters()}


def assert_frozen(system, before):
    for n, p in system.named_parameters():
        if p.requires_grad or p.grad is not None or not torch.equal(p, before[n]):
            raise RuntimeError(f'Twin parameter changed or received gradients: {n}')


def array(t):
    return t.detach().cpu().numpy()


def evaluate(system, drive, target, path):
    with torch.no_grad():
        field = system.propagate(drive) # see line 3201 of holo-twin/src/twin/model.py
        intensity = system.get_intensity(field)
        if not torch.isfinite(intensity).all():
            raise RuntimeError('Non-finite evaluation')
        np.savez_compressed(path, field=array(field[0]), intensity=array(intensity[0]))
        y, x = torch.meshgrid(torch.arange(intensity.shape[-2], device=drive.device),
                              torch.arange(intensity.shape[-1], device=drive.device), indexing='ij')
        centre = (y - intensity.shape[-2] // 2).square() + (x - intensity.shape[-1] // 2).square() <= 9 # TODO: get rid of hard-coded 3-pixel radius
        return {'mse': float(mse(intensity, target)),
                'sampled_intensity_sum': float(intensity.sum()),
                'centre_radius3_intensity_fraction': float(intensity[0][centre].sum() / intensity.sum().clamp_min(1e-8))}


# TODO: this is extra, get rid of provenance
def provenance(out):
    records = {}
    for repo in ['sail-far-field', 'holo-twin']:
        def git(*args):
            return subprocess.run(['git', '-C', str(ROOT / repo), *args],
                                  capture_output=True, text=True, check=True).stdout
        records[repo] = {'commit': git('rev-parse', 'HEAD').strip(),
                         'status': git('status', '--short')}
        (out / f'{repo}.diff').write_text(git('diff', 'HEAD'))
    # Include the untracked integration source and the actual imported SAIL files.
    paths = [Path(__file__), Path(__file__).with_name('replay.py'),
             ROOT / 'sail-far-field/code/method/HALO.py',
             ROOT / 'sail-far-field/code/method/patching.py']
    source_dir = out / 'source'
    source_dir.mkdir()
    for path in paths:
        (source_dir / path.name).write_bytes(path.read_bytes())
    records['source_sha256'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    return records


def train_arm(halo, tokens, target, system, cfg, dest):
    before = snapshot(system)
    optimizer = torch.optim.AdamW(halo.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    halo.train()
    start = time.perf_counter()
    if target.device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    with (dest / 'loss.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['step', 'mse_before_update', 'elapsed_seconds', 'min_channel_norm', 'head_gradient_norm'])
        for step in range(cfg['steps']):
            optimizer.zero_grad(set_to_none=True)
            phase, drive, min_norm = predict(halo, tokens, cfg['size'])
            intensity = system.get_intensity(system.propagate(drive))
            loss = mse(intensity, target)
            if not torch.isfinite(loss) or float(min_norm.detach()) == 0:
                raise RuntimeError('Non-finite loss or singular atan2 input')
            loss.backward()
            grads = [p.grad for p in halo.parameters() if p.grad is not None]
            if not grads or any(not torch.isfinite(g).all() for g in grads):
                raise RuntimeError('Missing or non-finite HALO gradients')
            head_grad = float(halo.head.weight.grad.norm())
            if step == 0 and head_grad == 0:
                raise RuntimeError('No gradient reaches HALO head')
            optimizer.step()
            if target.device.type == 'cuda':
                torch.cuda.synchronize()
            writer.writerow([step + 1, float(loss.detach()), time.perf_counter() - start,
                             float(min_norm.detach()), head_grad])
            if step % max(1, cfg['steps'] // 10) == 0 or step == cfg['steps'] - 1:
                f.flush()
                print(f'{dest.parent.name}/{dest.name} {step+1}/{cfg["steps"]}: {float(loss.detach()):.6f}', flush=True)
    assert_frozen(system, before)
    elapsed = time.perf_counter() - start
    halo.eval()
    with torch.no_grad():
        phase, drive, _ = predict(halo, tokens, cfg['size'])
    torch.save({k: v.detach().cpu() for k, v in halo.state_dict().items()}, dest / 'halo_final.pt')
    np.save(dest / 'phase_radians.npy', array(phase[0]))
    np.save(dest / 'drive.npy', array(drive[0]))
    return drive, {'training_seconds': elapsed, 'seconds_per_step': elapsed / cfg['steps'],
                   'twin_unchanged': True,
                   'process_peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024),
                   'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated() if target.device.type == 'cuda' else None}


def plot_seed(seed_dir, target):
    target_np = array(target[0])
    panels, labels = [target_np], ['Target']
    for arm in ['ideal_trained', 'twin_trained']:
        for system in ['ideal', 'imperfect']:
            raw = np.load(seed_dir / arm / f'{system}_continuous.npz')['intensity']
            panels.append(raw / max(raw.mean(), 1e-8) * target_np.mean())
            labels.append(f'{arm}\non {system}')
    fig, axes = plt.subplots(2, 5, figsize=(17, 7))
    errors = [np.log1p(np.abs(p - target_np)) for p in panels]
    limit = max(float(e.max()) for e in errors) or 1
    for i, (panel, error, label) in enumerate(zip(panels, errors, labels)):
        axes[0, i].imshow(panel, cmap='gray', vmin=0, vmax=1)
        axes[0, i].set_title(label)
        im = axes[1, i].imshow(error, cmap='magma', vmin=0, vmax=limit)
        for ax in axes[:, i]:
            ax.axis('off')
    fig.colorbar(im, ax=list(axes[1]), shrink=0.6, label='log(1 + absolute error), unclipped')
    fig.suptitle('Scale 1; images matched to target mean. Brightness normalization hides throughput changes.')
    fig.savefig(seed_dir / 'comparison.png', dpi=140)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for arm in ['ideal_trained', 'twin_trained']:
        rows = np.genfromtxt(seed_dir / arm / 'loss.csv', delimiter=',', names=True, ndmin=1)
        axes[0].semilogy(rows['step'], rows['mse_before_update'], label=arm)
        axes[1].semilogy(rows['elapsed_seconds'], rows['mse_before_update'], label=arm)
    for ax, xlabel in zip(axes, ['Step', 'Elapsed seconds']):
        ax.set(xlabel=xlabel, ylabel='Training MSE'); ax.legend()
    fig.tight_layout(); fig.savefig(seed_dir / 'loss.png', dpi=140); plt.close(fig)


def summarize(records):
    paired = []
    for seed, results in records.items():
        a, b = results['ideal_trained'], results['twin_trained']
        comparisons = {}
        for key in ['imperfect_continuous', 'imperfect_256', 'imperfect_1024', 'imperfect_tiles8']:
            av, bv = a[key]['mse'], b[key]['mse']
            comparisons[key] = {'baseline_mse': av, 'twin_mse': bv,
                                'improvement_percent': 100 * (av - bv) / max(av, 1e-12),
                                'intensity_sum_ratio': b[key]['sampled_intensity_sum'] / max(a[key]['sampled_intensity_sum'], 1e-12)}
        paired.append({'seed': int(seed), **comparisons})
    improvements = [r['imperfect_continuous']['improvement_percent'] for r in paired]
    wins = sum(v > 0 for v in improvements)
    ranking_stable = all((r['imperfect_continuous']['improvement_percent'] > 0) ==
                         (r['imperfect_tiles8']['improvement_percent'] > 0) for r in paired)
    return {'paired_results': paired, 'median_improvement_percent': float(np.median(improvements)),
            'range_improvement_percent': [min(improvements), max(improvements)],
            'improved_seeds': wins, 'seed_count': len(paired), 'tiles8_ranking_stable': ranking_stable,
            'five_seed_engineering_criterion_met': bool(len(paired) >= 5 and wins / len(paired) >= 0.8 and np.median(improvements) >= 10 and ranking_stable)}


def run(cfg, out):
    if cfg['geometry']['scale'] != 1 or cfg['geometry'].get('fov', 1) != 1:
        raise ValueError('Experiment 01 requires scale=1 and fov=1')
    if cfg['size'] < 16 or cfg['size'] % 2 or cfg['steps'] < 1 or cfg['threads'] < 1:
        raise ValueError('size must be even and >=16; steps and threads must be positive')
    if not cfg['seeds'] or len(set(cfg['seeds'])) != len(cfg['seeds']):
        raise ValueError('Provide distinct seeds')
    if not np.isfinite(cfg['lr']) or cfg['lr'] <= 0 or not np.isfinite(cfg['weight_decay']) or cfg['weight_decay'] < 0:
        raise ValueError('Invalid optimizer settings')
    if any(cfg['imperfect']['active'].get(k, False) for k in ['camera', 'background', 'slm_field']):
        raise ValueError('This experiment keeps camera/background/slm_field disabled')
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError('Output must be new or empty')
    torch.set_num_threads(cfg['threads'])
    torch.manual_seed(0)
    geo = OpticsGeometry(slm_pixels=(cfg['size'], cfg['size']), **cfg['geometry'])
    target_path = ROOT / cfg['target']
    with Image.open(target_path) as source:
        image = source.convert('L')
        if image.size != (cfg['size'], cfg['size']):
            image = image.resize((cfg['size'], cfg['size']), Image.Resampling.BILINEAR)
    target = torch.tensor(np.asarray(image).copy(), dtype=torch.float32, device=geo.device)[None] / 255
    if target.mean() <= 0:
        raise ValueError('Target must have nonzero brightness')
    systems = {'ideal': build_system(geo, {}), 'imperfect': build_system(geo, cfg['imperfect'])}
    check_cfg = copy.deepcopy(cfg['imperfect'])
    check_cfg['model']['pupil_num_tiles'] = 8
    systems['imperfect_tiles8'] = build_system(geo, check_cfg)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'config.json', cfg)
    manifest = {'geometry': asdict(geo), 'torch': torch.__version__, 'numpy': np.__version__,
                'python': platform.python_version(), 'platform': platform.platform(),
                'target_sha256': hashlib.sha256(target_path.read_bytes()).hexdigest(),
                'target_preparation': 'grayscale; PIL bilinear only if size differs; loss target equals input at scale 1',
                'sources': provenance(out)}
    write_json(out / 'manifest.json', manifest)
    np.save(out / 'target_input.npy', array(target[0])); np.save(out / 'target_replay.npy', array(target[0]))
    image.save(out / 'target.png')
    for name, system in systems.items():
        system.save(out / f'system_{name}.pt')
    tokens = patchify(target, cfg['size'] // 2)
    records = {}
    for seed in cfg['seeds']:
        seed_dir = out / f'seed_{seed}'; seed_dir.mkdir()
        torch.manual_seed(seed)
        halo = HALO(H=cfg['size'], W=cfg['size'], p=cfg['size']//2,
                    in_channels=1, out_channels=2, output_mode='patch', **cfg['halo']).to(geo.device)
        initial = {k: v.detach().cpu().clone() for k, v in halo.state_dict().items()}
        torch.save(initial, seed_dir / 'halo_initial.pt')
        records[str(seed)] = {}
        for arm, training_system in [('ideal_trained', 'ideal'), ('twin_trained', 'imperfect')]:
            dest = seed_dir / arm; dest.mkdir()
            halo.load_state_dict(initial)
            torch.manual_seed(seed)
            drive, metrics = train_arm(halo, tokens, target, systems[training_system], cfg, dest)
            with torch.no_grad():
                np.save(dest / 'actual_lut_phase.npy', array(systems['imperfect'].lut(drive)[0]))
            for name, system in systems.items():
                key = name + '_continuous' if name != 'imperfect_tiles8' else name
                metrics[key] = evaluate(system, drive, target, dest / f'{key}.npz')
            for levels in [256, 1024]:
                quantized = torch.round(drive * (levels - 1)) / (levels - 1)
                np.save(dest / f'drive_{levels}.npy', array(quantized[0]))
                key = f'imperfect_{levels}'
                metrics[key] = evaluate(systems['imperfect'], quantized, target, dest / f'{key}.npz')
            write_json(dest / 'metrics.json', metrics)
            records[str(seed)][arm] = metrics
        plot_seed(seed_dir, target)
        write_json(out / 'summary.json', summarize(records))
        del halo, initial
    write_json(out / 'complete.json', {'status': 'complete', 'seeds': cfg['seeds'], 'steps_per_arm': cfg['steps']})
    print(json.dumps(summarize(records), indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('experiment_01.json'))
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--pilot', action='store_true', help='128 pixels, 100 steps, seed 0; still scale 1')
    parser.add_argument('--size', type=int)
    parser.add_argument('--steps', type=int)
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--device', choices=['cpu', 'cuda'])
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if args.pilot:
        cfg.update(size=128, steps=100, seeds=[0])
    for key in ['size', 'steps', 'seeds']:
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    if args.device:
        cfg['geometry']['device'] = args.device
    run(cfg, args.output)


if __name__ == '__main__':
    main()
