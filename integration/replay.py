"""Replay an exported SAIL phase through controlled holo-twin scenarios."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/holograms-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "holo-twin"))
from src.twin.model import AberrCoefficients, HoloSystem, ModuleFlags, OpticsGeometry


def phase_to_drive(phase, levels=None):
    """Nominal 2π drive encoding; not an inverse of the actual device LUT."""
    drive = torch.remainder(phase, 2 * torch.pi) / (2 * torch.pi)
    if levels is not None:
        drive = torch.round(drive * (levels - 1)) / (levels - 1)
    return drive


def build_system(geometry, scenario):
    # Construct each case afresh: no stale frozen-module caches across a sweep.
    kwargs = dict(pupil_num_tiles=4, crosstalk_use_residual=False,
                  crosstalk_fast_approx=False)
    kwargs.update(scenario.get("model", {}))
    if "pupil_init_coeffs" in kwargs:
        kwargs["pupil_init_coeffs"] = AberrCoefficients(**kwargs["pupil_init_coeffs"])
    system = HoloSystem(geometry, **kwargs)
    if "camera_affine" in scenario:
        system.camera.affine_params = scenario["camera_affine"]
    system.set_active(default=False, flags=ModuleFlags(**scenario.get("active", {})))
    system.set_unfrozen(default=False)
    return system


def mean_normalize(x):
    return x / x.mean().clamp_min(1e-12)


def run(args):
    phase_np = np.load(args.phase, allow_pickle=False)
    if phase_np.ndim != 2 or not np.issubdtype(phase_np.dtype, np.floating):
        raise ValueError("phase must be a 2D floating-point .npy array in radians")
    if not np.isfinite(phase_np).all():
        raise ValueError("phase contains non-finite values")
    if args.levels is not None and args.levels < 2:
        raise ValueError("levels must be at least 2")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("output must be new or empty")
    config = json.loads(args.config.read_text())
    geometry_options = dict(scale=2, device="cpu")
    geometry_options.update(config.get("geometry", {}))
    if "slm_pixels" in geometry_options:
        if tuple(geometry_options.pop("slm_pixels")) != phase_np.shape:
            raise ValueError("configured SLM shape does not match the phase; no implicit resizing")
    geometry = OpticsGeometry(slm_pixels=phase_np.shape, **geometry_options)
    scenarios = [{"name": "reference"}] + config["scenarios"]
    names = [s["name"] for s in scenarios]
    if len(set(names)) != len(names) or any(not n.replace("_", "").isalnum() for n in names):
        raise ValueError("scenario names must be unique alphanumeric/underscore identifiers")
    phase = torch.as_tensor(phase_np, dtype=torch.float32, device=geometry.device)
    drive = phase_to_drive(phase, args.levels)
    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / "drive.npy", drive.cpu().numpy())
    records, previews = [], []
    reference = None
    with torch.no_grad():
        for scenario in scenarios:
            print(f"Replaying {scenario['name']}...", flush=True)
            system = build_system(geometry, scenario)
            field = system.propagate(drive)[0]
            intensity = system.get_intensity(field)
            camera = system.camera(intensity.unsqueeze(0))[0]
            if not torch.isfinite(intensity).all() or not torch.isfinite(camera).all():
                raise RuntimeError(f"Non-finite output in {scenario['name']}")
            if reference is None:
                reference = intensity.clone()
            np.savez_compressed(args.output / f"{scenario['name']}.npz",
                                field=field.cpu().numpy(), intensity=intensity.cpu().numpy(),
                                camera=camera.cpu().numpy())
            records.append(dict(name=scenario["name"],
                mean_normalized_mse_vs_reference=float((mean_normalize(intensity) - mean_normalize(reference)).square().mean()),
                sampled_intensity_sum=float(intensity.sum()),
                intensity_sum_ratio_vs_reference=float(intensity.sum() / reference.sum().clamp_min(1e-12)),
                camera_active=system.camera.is_active))
            previews.append(intensity.cpu().numpy())
            del system
    vmax = max(float(np.quantile(x, 0.995)) for x in previews)
    fig, axes = plt.subplots(1, len(previews), figsize=(4 * len(previews), 4), squeeze=False)
    for ax, name, data in zip(axes[0], names, previews):
        ax.imshow(data, cmap="magma", vmin=0, vmax=max(vmax, 1e-12))
        ax.set_title(name)
        ax.set_axis_off()
    fig.suptitle("Optical replay intensity — shared display scale (bright peaks clipped)")
    fig.tight_layout()
    fig.savefig(args.output / "comparison.png", dpi=160)
    plt.close(fig)
    metadata = dict(input=str(args.phase.resolve()), encoding="remainder(phase, 2pi) / 2pi",
                    levels=args.levels, geometry=asdict(geometry), scenarios=scenarios,
                    metrics=records, torch_version=torch.__version__)
    (args.output / "results.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved to {args.output.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", type=Path)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("scenarios.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--levels", type=int, help="optional drive quantization, e.g. 256 or 1024")
    run(parser.parse_args())
