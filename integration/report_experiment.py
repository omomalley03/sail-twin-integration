"""Summarize the paired experiment, distinguishing central-spot and image errors."""
import argparse
import json
from pathlib import Path
import numpy as np


def report(out):
    cfg = json.loads((out / 'config.json').read_text())
    summary = json.loads((out / 'summary.json').read_text())
    target = np.load(out / 'target_replay.npy')
    target_norm = target / max(float(target.mean()), 1e-8)
    y, x = np.indices(target.shape)
    outside = (y-target.shape[0]//2)**2 + (x-target.shape[1]//2)**2 > 9
    lines = ['# Experiment 01 results', '',
             f"Scale 1; {cfg['size']}×{cfg['size']} SLM and replay; {cfg['steps']} steps per arm.", '',
             'Both arms use paired initialization. A trains on the idealized twin; B trains on the imperfect twin. The following values evaluate both on the imperfect twin.', '',
             '| Seed | A full MSE | B full MSE | A outside-centre MSE | B outside-centre MSE | A central fraction | B central fraction |',
             '|---|---:|---:|---:|---:|---:|---:|']
    diagnostics = []
    for pair in summary['paired_results']:
        seed = pair['seed']
        stats = []
        for arm in ['ideal_trained', 'twin_trained']:
            folder = out / f'seed_{seed}' / arm
            data = np.load(folder / 'imperfect_continuous.npz')['intensity']
            norm = data / max(float(data.mean()), 1e-8)
            err = (norm-target_norm)**2
            stats.append({'full_mse': float(err.mean()), 'outside_centre_mse': float(err[outside].mean()),
                          'central_fraction': float(data[~outside].sum()/max(float(data.sum()), 1e-8))})
        a, b = stats
        lines.append(f"| {seed} | {a['full_mse']:.4g} | {b['full_mse']:.4g} | {a['outside_centre_mse']:.4g} | {b['outside_centre_mse']:.4g} | {a['central_fraction']:.2%} | {b['central_fraction']:.2%} |")
        diagnostics.append({'seed': seed, 'ideal_trained': a, 'twin_trained': b})
    outer_wins = sum(d['twin_trained']['outside_centre_mse'] < d['ideal_trained']['outside_centre_mse'] for d in diagnostics)
    lines += ['', f"Median full-field MSE reduction: {summary['median_improvement_percent']:.3f}%.",
              f"Improved seeds: {summary['improved_seeds']}/{summary['seed_count']}. Eight-tile ranking stable: {summary['tiles8_ranking_stable']}.",
              f"Outside-centre error improved in {outer_wins}/{len(diagnostics)} seeds.",
              f"Predeclared five-seed numerical criterion met: {summary['five_seed_engineering_criterion_met']}.", '',
              'Outside-centre MSE excludes a radius-3-pixel disk only for this post-run diagnostic. It uses the same full-field mean normalization as the primary metric. Training and the primary metric have no mask.', '',
              'Inspect the comparison plots: a large reduction in full-field error can be driven by suppressing the central spot without improving recognizable image detail. The numerical criterion alone is not a demonstration of satisfactory photographic reconstruction.', '',
              'Quantized 256/1024-level results and sampled intensity ratios are in summary.json; checkpoints and raw complex replay fields are preserved. This is one image and one known synthetic system, not a generalization or calibration result.', '']
    (out / 'REPORT.md').write_text('\n'.join(lines))
    (out / 'image_diagnostics.json').write_text(json.dumps(diagnostics, indent=2) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    report(parser.parse_args().output)
