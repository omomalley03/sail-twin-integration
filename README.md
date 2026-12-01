# HALO and Holo-Twin implementation and integration in simulation

This repo uses Dilawer Singh's [SAIL far-field](https://github.com/dilawersingh/sail-far-field) for hologram generation and Antoni Wojcik's [holo-twin](https://github.com/antoni-wojcik/holo-twin) for digital twin propagation and parameterization.

**SAIL (self-attention in-the-loop)** is a new computer-generated hologram (CGH) algorithm to generate far-field holograms from target images. In this repo, a single hologram is optimized for a specific target image, though the model can also be trained using a large set of target images to predict new holograms for unseen images in inference time (with the model weights frozen). The propagation model from the hologram plane to the far-field is modeled as a fourier transform (FFT).

**Holo-Twin** addresses a different problem: when a CGH is optimized, it may report a low loss (measured by normalized MSE, SSIM, or a similar metric), but may perform poorly on a physical benchtop setup if the simulated propagation in the CGH optimization loop does not account for the optical aberrations and physical imperfections included in the experimental setup.

To address this problem, Holo-Twin fits a digital twin of the physical setup, so that (1) blame for particular imperfections in image replay can be assigned to specific components, (2) we can simulate more accurately what will happen when a particular CGH is displayed on an SLM in the experimental setup, and (3) higher-quality CGHs can be generated that take into account the specific imperfections of a given experimental setup.

This repo focuses on point (3) -- by fitting a digital twin to a ground-truth optical system and using that fitted digital twin as the propagation model in SAIL.

This repo implements both SAIL ([`train_eval_experiment.ipynb`](train_eval_experiment.ipynb)) and Holo-Twin ([`holo_twin_parameter_recovery.ipynb`](holo_twin_parameter_recovery.ipynb)), and combines the two to create holograms using the fitted digital twin (DT) as the propagation model in the CGH algorithm ([`calibrate_train_eval_experiment.ipynb`](calibrate_train_eval_experiment.ipynb)).

**This repo is simulation-only at the moment** -- the ground-truth system that the DT is fit to is not a physical system that is characterized using actual SLM drives and camera-captured images, but rather simulated SLM drives that are propagated through a `HoloSystem` class with frozen weights. The parameters of the ground-truth `HoloSystem` class are regressed using the Holo-Twin model.

**To use,** pick a `.png` image from the [`targets/`](targets/) folder and follow the notes + code in the jupyer notebook [`calibrate_train_eval_experiment.ipynb`](calibrate_train_eval_experiment.ipynb).

In this repo, set the ground-truth system parameters and optics geometry (SLM specs, focal length, wavelength, etc.). Pick how many random SLM screens you want to use for characterizing the system.

The digital twin will be fitted to the ground-truth system, then this DT is used as the forward model in the SAIL optimization loop. A different SAIL model can be (and by default, is) trained on the ideal far-field propagation model (the FFT) to identify performance gains that come from using the fitted digital twin as opposed to ideal FFT.

Any holograms generated (e.g., the ideal fft hologram and the fitted twin hologram) are sent through the ground-truth model and evaluted using NMSE, SSIM, PSNR, and zero-order diffraction (ZOD) intensity.

## RESULTS:

With the current settings in [`calibrate_train_eval_experiment.ipynb`](calibrate_train_eval_experiment.ipynb) (780px resolution), training on the learned twin achives lower MSE, higher SSIM and PSNR, and lower percentage of total replay intensity that falls within the central ZOD disk (radius set to 2% the width of the replay field). This runs in about 3-5 minutes on my CPU.

The `masked_mse` loss combines MSE outside the center disk with a central light penalty. When using masked MSE as the hologram loss (the first two rows of the table below), using the calibrated twin achieves better results than using the FFT, but using regular MSE as the loss (and SSIM, but not shown here), the ideal FFT propagation performs better than when using the learned twin. However, using `loss=masked_mse` and training with the learned twin performs better than using `loss=mse` and training with the ideal FFT when comparing performance in the ground-truth replay field.

This is likely due to the ZOD dominating the gradients during backprop, and so the detail outside of the center suffers; masking the center allows more optimization everywhere else, and adding in a penalty to suppress as much ZOD as possible gives a good balance.

| Regime | Trained on | Loss | Tested on | Full MSE | MSE outside center | SSIM | PSNR (dB) | Center % | Intensity sum |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ideal FFT | `sail_fft` | `masked_mse` | `ground_truth` | 1328 | 1.541 | 0.2352 | 17.70 | 4.733 | 3.807e+05 |
| Learned twin | `learned_twin` | `masked_mse` | `ground_truth` | 0.6244 | 0.4311 | 0.2511 | 22.83 | 0.094 | 3.301e+05 |
| Ideal FFT | `sail_fft` | `mse` | `ground_truth` | 1318 | 1.542 | 0.2351 | 17.70 | 4.698 | 3.807e+05 |
| Learned twin | `learned_twin` | `mse` | `ground_truth` | 10.45 | 10.44 | 0.0057 | 9.10 | 0.224 | 3.448e+05 |

### Summary of experiments:

We can train holograms using different loss functions (`mse`, `masked_mse`, `ssim`) and different propagation models to go from SLM to far-field (ideal FFT `sail_fft`, `learned_twin`, `ground_truth`) and the learned hologram can be propagated through any of those systems (ideal FFT `sail_fft`, `learned_twin`, `ground_truth`). Using `masked_mse` as the HALO loss function and the learned twin HoloSystem achieves the best image reconstruction in the ground-truth replay field.

## Proposed next steps:

- Use the benchtop setup to build the digital twin from experimental hologram + image pairs, and test the hologram creation on the physical system.
- Do batched SAIL to train a model to predict holograms from images in inference time (not a new optimization loop per image). Do the same comparison there of training on ideal vs. twin and testing on ground-truth.
