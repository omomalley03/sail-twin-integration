"""Audit saved experiment artifacts by reloading checkpoints and replaying commands."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from replay import HoloSystem
from train_halo_twin import HALO, patchify, predict, mse, summarize


def verify(out):
    cfg = json.loads((out / 'config.json').read_text())
    complete = json.loads((out / 'complete.json').read_text())
    assert cfg['geometry']['scale'] == 1
    assert complete == {'status': 'complete', 'seeds': cfg['seeds'], 'steps_per_arm': cfg['steps']}
    torch.set_num_threads(cfg['threads'])
    target = torch.from_numpy(np.load(out / 'target_replay.npy'))[None]
    np.testing.assert_array_equal(np.load(out / 'target_input.npy'), target[0].numpy())
    assert tuple(target.shape) == (1, cfg['size'], cfg['size'])
    systems = {name: HoloSystem.load(out / f'system_{name}.pt', device='cpu')
               for name in ['ideal', 'imperfect', 'imperfect_tiles8']}
    for system in systems.values():
        assert system.geometry.scale == 1
        assert not any(p.requires_grad for p in system.parameters())
    records = {}
    with torch.no_grad():
        for seed in cfg['seeds']:
            seed_dir = out / f'seed_{seed}'
            assert (seed_dir / 'comparison.png').is_file() and (seed_dir / 'loss.png').is_file()
            halo = HALO(H=cfg['size'], W=cfg['size'], p=cfg['size']//2,
                        in_channels=1, out_channels=2, output_mode='patch', **cfg['halo']).eval()
            halo.load_state_dict(torch.load(seed_dir / 'halo_initial.pt', weights_only=True, map_location='cpu'))
            _, initial_drive, _ = predict(halo, patchify(target, cfg['size']//2), cfg['size'])
            initial_losses = {arm: float(mse(systems[system](initial_drive), target)) for arm, system in
                              [('ideal_trained', 'ideal'), ('twin_trained', 'imperfect')]}
            records[str(seed)] = {}
            for arm in ['ideal_trained', 'twin_trained']:
                dest = seed_dir / arm
                rows = np.genfromtxt(dest / 'loss.csv', delimiter=',', names=True, ndmin=1)
                assert len(rows) == cfg['steps'] and np.isfinite(rows['mse_before_update']).all()
                np.testing.assert_allclose(rows['mse_before_update'][0], initial_losses[arm], atol=3e-5, rtol=3e-5)
                np.testing.assert_array_equal(rows['step'], np.arange(1, cfg['steps'] + 1))
                halo.load_state_dict(torch.load(dest / 'halo_final.pt', weights_only=True, map_location='cpu'))
                phase, drive, _ = predict(halo, patchify(target, cfg['size']//2), cfg['size'])
                np.testing.assert_allclose(phase[0], np.load(dest / 'phase_radians.npy'), atol=2e-5, rtol=2e-5)
                np.testing.assert_allclose(drive[0], np.load(dest / 'drive.npy'), atol=2e-5, rtol=2e-5)
                np.testing.assert_allclose(systems['imperfect'].lut(drive)[0], np.load(dest / 'actual_lut_phase.npy'), atol=2e-5, rtol=2e-5)
                metrics = json.loads((dest / 'metrics.json').read_text())
                assert metrics['twin_unchanged']
                commands = {'ideal_continuous': ('ideal', drive), 'imperfect_continuous': ('imperfect', drive),
                            'imperfect_tiles8': ('imperfect_tiles8', drive)}
                for levels in [256, 1024]:
                    q = torch.round(drive * (levels-1)) / (levels-1)
                    np.testing.assert_allclose(q[0], np.load(dest / f'drive_{levels}.npy'), atol=2e-5, rtol=2e-5)
                    commands[f'imperfect_{levels}'] = ('imperfect', q)
                for key, (system_name, command) in commands.items():
                    field = systems[system_name].propagate(command)
                    intensity = field.abs().square()
                    with np.load(dest / f'{key}.npz') as saved:
                        np.testing.assert_allclose(field[0], saved['field'], atol=3e-5, rtol=3e-5)
                        np.testing.assert_allclose(intensity[0], saved['intensity'], atol=3e-5, rtol=3e-5)
                    np.testing.assert_allclose(float(mse(intensity, target)), metrics[key]['mse'], atol=3e-5, rtol=3e-5)
                    np.testing.assert_allclose(float(intensity.sum()), metrics[key]['sampled_intensity_sum'], rtol=3e-5)
                records[str(seed)][arm] = metrics
            print(f'Verified seed {seed}: final HALO, twin checkpoints, fields, quantization, metrics.', flush=True)
    assert summarize(records) == json.loads((out / 'summary.json').read_text())
    print(f'PASS: {len(records)} paired seeds, scale 1, {cfg["steps"]} steps per arm.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    verify(parser.parse_args().output)
