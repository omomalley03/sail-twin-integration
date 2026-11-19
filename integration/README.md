# SAIL ↔ holo-twin integration

The recommended architecture is **HALO as the hologram generator, holo-twin as its differentiable forward model**. Start with a fixed simulated system; train the generator through that system while keeping the system parameters frozen.

SAIL names the camera-in-the-loop training procedure; HALO is the generator class. Your `generate_hologram.py` currently trains HALO against ideal simulated diffraction, independently for each input image. The first integrated version should preserve that per-image workflow.

## 1. Replay existing holograms — implemented

From the `Holograms` workspace:

```bash
holo-twin/.venv/bin/python integration/replay.py \
  sail-far-field/demo_output/hologram/phase_radians.npy \
  --config integration/scenarios.json \
  --output integration/results/my_sweep
```

Use a new output directory each time. Add `--levels 256` or `--levels 1024` to simulate discrete drive levels. The default uses continuous drive. Dependencies are available in the existing holo-twin environment.

The tool reads a 2D floating-point phase array, keeps its SLM dimensions, and evaluates identical drive values under each system configuration. It saves:

- `drive.npy`: normalized SLM commands, in [0, 1].
- `<scenario>.npz`: complex optical `field`, raw optical `intensity`, and `camera` output. When the camera module is disabled, `camera` equals optical intensity.
- `comparison.png`: optical intensities with one shared display scale.
- `results.json`: input path, encoding, quantization, geometry, scenario settings and comparison metrics.

The bundled sweep includes an idealized reference, LUT phase spans of 1.8π and 2.2π, pixel-module crosstalk widths of 0.2 and 0.5 pixels, and pupil coma of 2 radians. Edit `scenarios.json` to add values or combine effects. `model` keys are `HoloSystem` constructor arguments; `active` keys are `ModuleFlags`. `geometry` keys are `OpticsGeometry` constructor arguments. Scalar pupil coefficients are supplied as a dictionary. Optional `camera_affine` supplies the camera affine setter's dictionary; also set `active.camera=true` to apply it.

These are illustrative systems, not a calibration of your apparatus. Geometry defaults are holo-twin's: 632.8 nm wavelength, 8 µm SLM pitch and 100 mm focal length. Supply your actual values for physically specific predictions. Camera simulation additionally requires appropriate sensor geometry, illumination scale and exposure.

The two pixel cases have identical fill/deadspace settings, so their difference isolates the change in sigma. Comparing either against the disabled-pixel reference also includes the enabled module's fill/deadspace effects. Do not label that difference a pure crosstalk effect.

### Results already generated

`results/existing_hologram/` contains the sweep of your existing 512×512 phase array, evaluated on a 1024×1024 optical replay grid. All six cases completed on CPU. Increasing pixel sigma from 0.2 to 0.5 substantially changes the pattern and concentrates more intensity near its centre in this example.

The metrics measure change from the reference, **not fidelity to the intended target**: no target image accompanies this phase in its folder. Mean-normalized MSE can be dominated by a bright zero order. The sampled intensity sum is not calibrated optical power or diffraction efficiency; it is useful for comparison on the same grid. Raw arrays retain peaks clipped in the preview.

### Interface conventions that matter

1. HALO exports radians; `HoloSystem.propagate(g)` expects normalized drive. The bridge uses `g = remainder(phi, 2π)/(2π)`, then lets the system's actual LUT determine physical phase. This models a nominal linear 2π encoder driving an imperfect system. It does not perform LUT compensation.
2. Do not use the phase PNG as the simulation input. It is an 8-bit visualization with a different offset convention. The .npy file retains the generated phase precision. Drive offset and wrap placement can matter once a nonlinear LUT, phase crosstalk or coherent background is present, even when an ideal model would regard the phase difference as equivalent.
3. holo-twin's disabled pixel module still applies the square-pixel sinc envelope. Your SAIL image generator defaults to a bare FFT. For a matched reference, use SAIL `pad_factor=2, apply_sinc=True, fill_factor=1` and twin `scale=2, fov=1`, with corrections disabled. This agreement is tested for square and rectangular even-sized grids.
4. `propagate(g)` returns the complex optical field; `get_intensity(U)` forms its squared magnitude; `system(g)` additionally applies the camera. Optical aberrations and camera registration/saturation are separate quantities.
5. Keep pixel pitch, field of view, padding, centring, target sampling and physical coordinates explicit. No resizing of the hologram is performed. Increasing `scale` increases replay sampling density, not the number of SLM pixels. For `fov=1`, replay sample spacing is λf/(N d) horizontally and λf/(M d) vertically, using consistent units and the padded dimensions M,N.
6. Construct fresh systems for parameter sweeps. holo-twin caches quantities when frozen; directly mutating frozen parameter tensors can leave cached physics stale.

## 2. Merge the generation pathways — implementation and roadmap

```text
Target intensity → HALO → SLM drive → frozen HoloSystem → optical intensity
       └──────────────────── reconstruction loss ────────────────────┘
                             gradients update HALO
```

### Stage A: one image, one known imperfect system

Implemented in the standalone `integration/train_halo_twin.py`, reusing HALO and patching without changing SAIL. The runner replaces ideal propagation with the frozen twin. Experiment 01 uses scale 1 throughout, with a 128×128 pilot and a 256×256 main experiment. See [EXPERIMENT_01.md](EXPERIMENT_01.md) for the concrete protocol.

Keep two target representations: an input image sampled for HALO's tokens, and the intensity target sampled on the twin's replay grid. Specify the physical target extent and interpolation rule. The existing generator's normalization multiplies by `size**2`; generalize it to the output pixel count or use mean normalization directly. Never silently compare a 128×128 target with a 256×256 replay.

For the first compatibility experiment, retain the two-channel HALO head, derive phase using atan2, and use the same nominal drive encoder as replay.py. Wrapping has a discontinuity and can cause difficulty when the system phase span is not exactly 2π. The preferred subsequent version predicts a bounded drive directly, e.g. a one-channel head followed by sigmoid; this lets the LUT inside the twin handle phase response, including devices with phase spans greater than 2π. Sigmoid may saturate near its limits, so monitor gradients.

Call `system.set_unfrozen(default=False)` and optimize only HALO parameters. **Do not wrap the twin forward pass in `torch.no_grad()` during generator training**: its parameters are frozen, but derivatives with respect to the SLM drive are required. The bridge tests verify this gradient path against finite differences for a nonideal LUT.

Initially optimize optical intensity with the camera disabled. Retain optical background when it belongs to the system under study. If the objective is specifically a camera image, enable the camera and prepare the target in camera coordinates; saturation can suppress useful gradients. Use identical masks and normalization for all compared methods.

Save the drive, actual LUT phase, generator checkpoint, system configuration/checkpoint, input target, loss history, final replay and quantized replay. Treat saved drive as the deployable hologram: an ideal nominal phase alone cannot fully describe a command for an imperfect LUT.

Acceptance: on the same fixed imperfect system and target, compare ideal-trained HALO with twin-trained HALO across several seeds at equal training budgets. Report target error and useful-region energy, including discrete-drive evaluation. Demonstrate a repeatable improvement, without fitting the system to make the loss easier.

### Stage B: establish the direct-optimization baseline

Reuse `holo-twin/src/cgh/optimize.py::generate_holograms` with `init_g` from HALO. This gives a useful intermediate product: image → existing HALO → a short twin-aware refinement of drive values.

Compare three methods on exactly the same system: ideal HALO, twin-trained HALO, and direct twin-aware CGH. Add HALO-initialized CGH to assess whether the generator saves optimization time. For one hologram set `batch_size=1, micro_batch_size=1`; the existing CGH default optimizes four holograms whose intensities are time-averaged. Set `mask_centre=False, dark_penalty=False` for the initial matched loss comparison, then introduce application-specific masks deliberately. The default centre mask is large on small grids.

### Stage C: separate the simulated apparatus from its fitted twin

For Stage A the known simulated system can itself supply exact gradients; there is no need to fit another twin first. To investigate calibration error, use holo-twin's existing `build_ground_truth` and simulation training pipeline:

1. Create a fixed simulated apparatus with known imperfections.
2. Generate calibration drive/capture pairs and fit an independently initialized twin.
3. Train HALO against the fitted twin, then evaluate generated commands on the simulated apparatus.
4. Compare with an oracle generator trained against the true simulated apparatus.

Keep held-out calibration patterns and target images. Fitting and testing solely on the same simulator gives an optimistic result and does not measure calibration robustness. The camera is part of the calibration observation model even if optical intensity is the final generation objective.

### Stage D: decide what “system-aware” means across systems

| Desired behavior | Training design |
|---|---|
| One fixed imperfect setup | Frozen twin; HALO optimized for that setup |
| One hologram tolerant of uncertain parameters | Minimize expected loss across sampled system parameters; also evaluate worst cases |
| Different hologram for each supplied setup | Condition HALO on system descriptors/maps as well as the image |
| Rapid adaptation to a newly fitted setup | Fine-tune HALO or refine its output against that setup's twin |

Training an unconditioned HALO over multiple twins produces robustness, not explicit adaptation to whichever system is later selected. A conditional model needs scalar descriptors for LUT/crosstalk/geometry and spatial inputs for illumination or phase-error maps, plus held-out systems for evaluation. Build that only after the fixed-system pathway is validated.

## Verification and current limits

```bash
holo-twin/.venv/bin/python integration/test_bridge.py
```

Five tests cover phase encoding, matched ideal propagation at scales 1 and 2, LUT and combined-system input gradients, HALO updates with frozen twin invariance, and summary serialization. The existing 512×512 hologram sweep also completed and its preview was inspected.

The replay tool currently builds synthetic systems from JSON; it does not load fitted checkpoints or spatial illumination/background maps. Those should be the next replay extensions when required. Its default sweep leaves camera effects disabled. The integrated HALO training loop is implemented; conditional generation and quantization-aware training remain planned work. Replay quantization uses real rounding; a training surrogate such as a straight-through estimator must be separately validated against the final rounded commands.


## Implemented HALO experiment (scale 1)

The paired frozen-twin training experiment is now implemented. See [EXPERIMENT_01.md](EXPERIMENT_01.md) for commands, outputs and interpretation. Its dedicated [experiment_01.json](experiment_01.json) uses **scale 1**, as requested, for both training and evaluation. The general roadmap above remains applicable to subsequent experiments. The replay sweep configuration remains independent.
