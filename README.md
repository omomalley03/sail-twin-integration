# HALO hologram training

Train two holograms for the supplied photograph, then replay both on the same imperfect optical system. The baseline trains on the idealized twin using full-field MSE (AdamW, learning rate 0.0001). The second run trains from the same random initialization through the frozen imperfect twin using outside-centre MSE plus a squared central-light fraction penalty (weight 30, disk radius 3, learning rate 0.0004). Both use a 256×256 SLM and scale 1. The supplied twin has a 1.8π LUT, 0.2-pixel crosstalk and 2-radian coma and astigmatism.

Use Python 3.10+ with the packages in requirements.txt. From this checkout, run:

```sh
python -m pip install -r requirements.txt
python train.py --output runs/first
```

Specify another prepared 256×256 image with `--target`, control the common initialization with `--seed`, or change the 1,000 updates per arm with `--steps`. Use a fresh output directory. Each arm writes its normalized SLM drive and raw imperfect-system replay into an NPZ file and a target-mean-matched grayscale preview into a PNG. The metrics JSON records full-field and outside-centre MSE and central-light fraction.

The experiment used the HALO implementation from SAIL and the optical model from holo-twin. Each source directory contains its original MIT license. The examples directory contains the prepared test image and the frozen ideal and imperfect model checkpoints from Experiment 01.
