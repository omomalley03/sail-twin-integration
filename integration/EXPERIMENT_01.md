# Experiment 01: HALO optimization through a frozen digital twin

Status: implemented in `train_halo_twin.py`. The user requested scale 1 for this experiment; all training, evaluation and numerical checks use scale 1.

## Question and hypothesis

For the same target image and optimization budget, does training HALO through a known imperfect HoloSystem produce a better reconstruction on that system than training HALO through an idealized HoloSystem?

This is single-image optimization, as in the existing SAIL `generate_hologram.py`. HALO's weights are optimized; the optical system remains fixed. No twin fitting, hardware acquisition, system conditioning or claims of generalization are part of this experiment.

## Fixed target and geometry

- Source target: `sail-far-field/output/my-image2/target.png`, the existing prepared 256×256 grayscale image. Reuse its padding and orientation.
- Main experiment: 256×256 SLM, `scale=1`, `fov=1`, `square_far_field=false`; optical output is 256×256.
- HALO input: the 256×256 target. Loss target: the same 256×256 image, with no interpolation, cropping or contrast adjustment. For the pilot only, resize to 128×128 with PIL bilinear interpolation; its input and loss targets are identical.
- Geometry: SLM pitch 8 µm, electrode width 7.8 µm, wavelength 632.8 nm, focal length 100 mm. These are synthetic example values, not measured hardware calibration.
- Camera, background and incident-field correction modules disabled; evaluate optical intensity. Camera defaults consequently do not affect this experiment.
- Start on CPU; record timing and peak memory for the pilot before launching the full set. CUDA can be selected if available, but paired comparisons must use the same device and precision.

Use scale 1 for BOTH training and evaluation, as requested. This experiment measures performance at the native replay samples; it does not establish quality between them. Merely upsampling a saved reconstruction is not equivalent to propagating a hologram on a denser grid.

## Systems

Construct systems afresh using `integration/replay.py::build_system`. Explicitly fix its numerical settings: `pupil_num_tiles=4`, `crosstalk_use_residual=false`, `crosstalk_fast_approx=false`. Preserve the other constructor defaults in the run manifest/checkpoint. Freeze only after configuring all modules.

**Idealized system:** all six correction modules disabled. It still includes the square-pixel sinc envelope, matching the sampling/envelope assumptions of the imperfect system's reference. Do not use the original bare-FFT generator as the primary control.

**Imperfect system:** snapshot the user's current combined scenario into a dedicated experiment config, so later edits to `scenarios.json` do not change this experiment:

```json
{
  "name": "combined",
  "active": {"lut": true, "pixel": true, "pupil": true},
  "model": {
    "lut_init_scale": 5.654866776461628,
    "crosstalk_init_sigma": [0.2, 0.2],
    "pupil_init_coeffs": {"coma": 2.0, "astigmatism": 2.0}
  }
}
```

The enabled pixel module includes its default fill/deadspace effects as well as phase crosstalk. The experiment tests compensation for the combined system, not attribution to individual effects. The 1.8π phase span may make some target accuracy unattainable; compensation need not recover the ideal quality completely.

## Generator and differentiable path

Keep the current HALO architecture and two-channel output unchanged for the first comparison: patch output, `d_model=256`, 16 attention heads, 4 layers, feedforward width 1024, dropout 0. Use patch size 128 at 256×256 (four tokens), matching the current default rule.

```text
256×256 target → patchify → HALO → unpatchify two channels a,b
    → phase = atan2(b,a)
    → drive = remainder(phase, 2π) / (2π)
    → frozen HoloSystem.propagate(drive)
    → optical intensity = |field|²
    → mean-normalized MSE against the 256×256 target
    → backward → update HALO weights only
```

Core implementation sketch (not a runnable script):

```python
system.set_unfrozen(default=False)
optimizer = torch.optim.AdamW(halo.parameters(), lr=1e-4, weight_decay=0.01)

field_channels = unpatchify(halo(tokens), H, W, patch, C=2)
phase = torch.atan2(field_channels[:, 1], field_channels[:, 0])
drive = phase_to_drive(phase)  # continuous; no rounding during training
replay_field = system.propagate(drive)
intensity = system.get_intensity(replay_field)
pred_norm = intensity / intensity.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
target_norm = target_replay / target_replay.mean().clamp_min(1e-8)
loss = (pred_norm - target_norm).square().mean()
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

Frozen parameters must not mean a detached forward pass: no `torch.no_grad()`, NumPy conversion or `.detach()` between HALO and the loss. Freeze the twin using its own API because it manages cached optics tensors. Do not recursively call `.train()` on a container holding the twin; train HALO separately.

Phase wrapping has a discontinuity, and a 1.8π LUT makes wrapping physically consequential. Preserve this encoding in both arms to isolate the forward-model change, monitor instability, and report it if it limits optimization. A one-channel sigmoid drive head is a subsequent experiment, not an unreported change to this comparison. Check the two-channel vector norm too: atan2 gradients become problematic near zero.

## Matched experiment matrix

For every seed, initialize HALO once and clone that exact state into two independent models. Start both optimizers from scratch with the same settings.

| Arm | Optimization forward model | Evaluation on ideal system | Evaluation on imperfect system |
|---|---|---|---|
| A: ideal-trained HALO | Idealized twin | A→ideal: control reconstruction | A→imperfect: uncorrected baseline |
| B: twin-trained HALO | Imperfect twin | B→ideal: compensation transfer diagnostic | B→imperfect: main result |

The primary comparison is **B→imperfect versus A→imperfect**. B→ideal need not improve: compensation is specific to the imperfect system.

Budget: 1,000 optimizer steps per arm, AdamW learning rate 1e-4 and weight decay 0.01, seeds 0–4, batch size 1, identical initialization within each seed. Use the final step as the primary result, not a cherry-picked best frame. Record loss versus both step count and wall time; equal steps do not imply equal compute cost.

The existing `my-image2/phase_radians.npy` may be replayed as a historical reference, but it is not a fair primary baseline: its training sampling and propagation assumptions differ, and generator weights were not saved.

## Execution order and gates

1. **Gradient and invariance checks at 16×16 or 32×32.** Retain the matched ideal-model tests, then extend the input-gradient check to the combined active system. Use a directional finite-difference check on drive values away from LUT knots and wrap boundaries. Check finite, nonzero gradients reach HALO's output head. Snapshot twin parameters and verify they remain unchanged after optimizer steps; their gradients must remain absent. The implemented tests cover the combined chain, finite differences, HALO updates and frozen twin invariance.
2. **Pilot at 128×128 SLM / 128×128 replay.** Downsample the source target for HALO input, prepare the corresponding interpolated loss target, use patch size 64, seed 0, and 100 steps per arm. Confirm finite outputs/losses, functioning gradients and viable CPU resource use. Plot losses; short-run improvement is diagnostic, not the final success criterion.
3. **Main paired experiment.** Use the prescribed 256×256 setup, five seeds and 1,000 steps per arm. If the pilot requires a learning-rate or budget adjustment, fix it for both arms and record the change before the main runs.
4. **Discrete-drive evaluation.** After training, round each arm's drive to 256 and 1024 levels and re-evaluate on the same imperfect system. Do not retrain or use a straight-through estimator in this first experiment.
5. **Numerical convergence spot-check.** Re-evaluate final commands with a fresh imperfect system using `pupil_num_tiles=8` in both pixel and pupil construction (the shared constructor argument keeps them synchronized). This checks whether the result depends strongly on the initial pupil discretization; label it as a numerical check, not a different physical system. A material ranking change blocks a confident conclusion until discretization is resolved.

If combined-system optimization fails, investigate one enabled module at a time using separate diagnostic runs. Do not silently replace the main experiment with an easier one.

## Loss, metrics and success criteria

Optimize full-field mean-normalized MSE; do not hide the centre/zero order with a mask. Do not add dark-region penalties in this initial comparison. Guard normalization with epsilon and log intensity sums so a low-power solution is visible.

Record per run:

- Full-field mean-normalized MSE against the fixed target, using raw unclipped arrays.
- Continuous, 8-bit and 10-bit drive results on the imperfect system.
- Sampled optical intensity sum and its ratio to the paired baseline. These are model/grid diagnostics, not calibrated watts or absolute efficiency.
- Time per step, total training time and final loss, plus any numerical failures.

Report all five paired results, median percentage MSE improvement `(MSE_A - MSE_B) / MSE_A * 100`, and the range. A useful predeclared engineering target is at least 10% median improvement and improvement in at least 4/5 seeds. This threshold is a proposed acceptance criterion, not an expected or demonstrated result. Also report whether the advantage survives quantization. Do not infer image or system generalization from one target and one known simulator.

Displays: target and the four train/evaluation combinations, all in grayscale. Normalize each predicted image to the same target mean for shape comparisons and use a common [0,1] display range. Clearly label that brightness normalization hides throughput changes, retain raw-array metrics, and show the target separately from the idealized reference. Include common-scale log(1 + absolute error) maps and the loss curves.

## Implementation and artifacts

The standalone `integration/train_halo_twin.py` exists and imports HALO/patching from SAIL and the existing bridge from integration. The two upstream repositories are unchanged by this implementation. The fixed `integration/experiment_01.json` is independent of the mutable sweep config. `integration/test_bridge.py` includes the combined gradient/invariance checks.

The output tree saves target input/replay arrays, initial and final HALO state dicts, final phase and normalized drive, actual LUT phase, optical complex field and intensity on both evaluation systems, rounded drives/results, per-step loss CSV and metrics JSON. Save system checkpoints and resolved constructor/geometry settings, seed, optimizer settings, interpolation method, input hashes, software versions and source revision/diff information with the experiment. Recompute every final reconstruction after the last optimizer update.

Success delivers an auditable demonstration that HALO can optimize through the frozen imperfect twin and compensate for that system. Calibration against an independent simulated apparatus, direct-CGH baselines, alternative drive heads, generalization to new images and robustness across systems follow after this integration is established.


## Running the implementation

From the Holograms workspace, run verification and the pilot:

```bash
holo-twin/.venv/bin/python integration/test_bridge.py
holo-twin/.venv/bin/python integration/train_halo_twin.py --pilot --output integration/results/experiment01_pilot_new
```

Run the prescribed main experiment:

```bash
holo-twin/.venv/bin/python integration/train_halo_twin.py --output integration/results/experiment01_main
```

The fixed defaults are in `integration/experiment_01.json`, independent of `scenarios.json`. Use a new output directory for each invocation; incomplete outputs are retained for diagnosis and cannot be overwritten. The runner does not resume interrupted optimization. `--steps`, `--size`, `--seeds`, and `--device` override the configuration and are recorded in the output. For example, `--size 256 --steps 10 --seeds 0` checks the full-resolution path quickly. Scale values other than 1 are rejected.

Files at the run root: resolved `config.json`, `manifest.json`, target PNG/arrays, three system checkpoints, source snapshots and repository diffs. Each seed stores a shared `halo_initial.pt` (both arms load exactly this state), and each arm stores `halo_final.pt`, phase/drive arrays, imperfect-system actual LUT phase, continuous and quantized replay arrays, loss CSV and metrics. `seed_N/comparison.png` shows the target and four train/evaluation combinations, with absolute error maps; `loss.png` plots loss versus steps and time.

`summary.json` is updated after each completed pair, including continuous/quantized errors, sampled intensity ratios, median/range improvement and whether the 8-tile numerical check changes the ranking. `complete.json` is written only when all requested pairs finish. A completed run is not a claim that the hypothesis passed: inspect `five_seed_engineering_criterion_met` and individual results. Peak RSS is a process-lifetime high-water mark, not an isolated per-arm allocation measurement.


Audit a completed run by reloading the HALO and twin checkpoints and independently recomputing final drives, replay fields, quantization and metrics:

```bash
holo-twin/.venv/bin/python integration/verify_experiment.py integration/results/experiment01_main
```

The evaluator also records the fraction of sampled intensity in a radius-3-pixel disk around the central order. This helps distinguish zero-order suppression from image reconstruction improvement; it is a diagnostic only, with no masking in the training loss. The error map uses log(1 + absolute error) to make smaller errors visible alongside bright central peaks.


Generate a human-readable report, including the supplemental outside-centre error diagnostic:

```bash
holo-twin/.venv/bin/python integration/report_experiment.py integration/results/experiment01_main
```

This writes `REPORT.md` and `image_diagnostics.json`. The diagnostic does not change the full-field training objective or the predeclared criterion.


## Completed run

`results/experiment01_main/` contains the completed 256×256 scale-1 experiment: five paired seeds, 1,000 steps per arm. The 128×128, 100-step pilot is in `results/experiment01_pilot/`. All five bridge tests passed, and `verification.log` in the main output records successful checkpoint replay verification for every seed, including both arms' shared starting state, final commands, quantization and metrics.

The main run achieved a 99.722% median reduction in full-field MSE, and the ranking survived 8/10-bit quantization and the eight-tile pupil check. However, outside-centre error worsened in all five seeds. The optimized holograms suppress the central spot but have worse photographic detail at this budget. The implemented integration and prescribed experiment are complete; satisfactory image compensation has not been demonstrated. See [the results report](results/experiment01_main/REPORT.md) and [seed 0 comparison](results/experiment01_main/seed_0/comparison.png).

The existing output directories are preserved; choose another `--output` name to run again. Subsequent experiments can examine the loss tradeoff, warm-starting, or a direct-drive head, keeping their results separate from this first experiment.
