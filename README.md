<h1 align="center">Temporal Extrapolation of Elastic Seismic Wave Propagation in Layered Media Using Neural Operators</h1>

<p align="center">
<b>Dibyajyoti Nayak</b><sup>*</sup>, <b>Yuze Pu</b><sup>*</sup>, <b>Kami Mohammadi</b>, <b>Somdatta Goswami</b><br>
Johns Hopkins University &nbsp;·&nbsp; University of Utah<br>
<sup>*</sup>Equal contribution
</p>

<p align="center">
<a href="https://arxiv.org/abs/2611.25130"><img src="https://img.shields.io/badge/arXiv-2611.25130-b31b1b.svg" alt="arXiv"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License"></a>
<img src="https://img.shields.io/badge/JAX-0.10.2-orange.svg" alt="JAX">
<img src="https://img.shields.io/badge/Flax-0.12.8-green.svg" alt="Flax">
</p>

<p align="center">
<img src="assets/schematic.png" width="85%" alt="TI-DeepONet with FNO correction">
</p>
<p align="center"><em>(a) One prediction step: TI-DeepONet learns the velocity rate, an embedded RK4 step advances the velocity, and the FNO corrects the result. (b) Step-by-step rollout beyond the training interval.</em></p>

## Overview

The framework predicts the velocity field of vertically propagating, horizontally polarized shear (SH) waves in four-layer soil columns, including at times beyond the interval seen in training. A time-integrator-embedded Deep Operator Network (TI-DeepONet) learns the velocity rate and advances the velocity with a fourth-order Runge-Kutta step. A Fourier Neural Operator (FNO) then adds a learned correction to the predicted field. The two networks are trained together.

Prediction starts from the reference velocity at the first two time levels and continues step by step, feeding back its own velocity predictions. The reference stress fields and the prescribed base forcing are supplied at every step, including beyond the training interval.

<p align="center">
<img src="assets/soil_column.png" width="60%" alt="Four-layer soil column">
</p>
<p align="center"><em>Four-layer soil column. Layer thicknesses and shear-wave velocities vary across profiles while the total depth is fixed. Depth points are spaced 1 m apart in the deep column and 0.25 m apart in the shallow column.</em></p>

## Results

Mean and median peak-normalized RMSE across profiles, over the full evaluation window and over the extrapolation interval alone:

| Case | Training interval | Extrapolation interval | Full window, mean | Full window, median | Extrapolation, mean | Extrapolation, median |
|---|---|---|---|---|---|---|
| Deep, 0.5 Hz | [0, 4) s | [4, 8] s | 1.88% | 1.85% | 2.59% | 2.54% |
| Deep, 3.5 Hz | [0, 2) s | [2, 4] s | 0.78% | 0.31% | 0.73% | 0.14% |
| Shallow, 3.5 Hz | [0, 1) s | [1, 2] s | 0.53% | 0.52% | 0.61% | 0.60% |
| Shallow, 6 Hz | [0, 0.5) s | [0.5, 1.5] s | 2.31% | 2.31% | 2.82% | 2.82% |

Below are results for the shallow profile with 6 Hz excitation, where the extrapolation interval is twice as long as the training interval.

<p align="center">
<img src="assets/surface_base_shallow6hz.png" width="95%" alt="Surface and base velocity histories">
</p>
<p align="center"><em>Surface and base velocity histories for the profiles with the lowest, near-median and highest error. Shading marks the extrapolation interval.</em></p>

<p align="center">
<img src="assets/seismogram_shallow6hz.png" width="95%" alt="Depth-time velocity seismograms">
</p>
<p align="center"><em>Depth-time velocity seismograms for the same profiles: reference (left) and prediction (right).</em></p>

<p align="center">
<img src="assets/error_distribution_shallow6hz.png" width="95%" alt="Error distribution">
</p>
<p align="center"><em>Distribution of the profile-wise error over 1000 profiles (left) and the error at each time level during the rollout (right).</em></p>

## Repository structure

```
.
├── train.py              # training for any of the four cases
├── inference.py          # step-by-step rollout of a trained model
├── evaluate.py           # peak-normalized RMSE, as reported in Table 3
├── assets/               # figures used in this README
├── tidon_fno/
│   ├── cases.py          # settings of the four cases
│   ├── data.py           # data loading and min-max scaling
│   ├── model.py          # TI-DeepONet, RK4 step and FNO correction
│   ├── models_DON.py     # branch and trunk networks
│   ├── models_fno.py     # FNO layers
│   └── utils_jax.py      # scaling and checkpoint helpers
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## Installation

```bash
git clone https://github.com/Centrum-IntelliPhysics/NeuralOperators_for_WavePropagation.git
cd NeuralOperators_for_WavePropagation
pip install -r requirements.txt
```

For GPU support, install the CUDA build of JAX instead, for example `pip install "jax[cuda12]==0.10.2"` (see the [JAX installation guide](https://jax.readthedocs.io/en/latest/installation.html)). The results in the paper were obtained on an NVIDIA A100 GPU.

## Data

The datasets will be made available soon.

Each case has its own folder containing five arrays:

| File | Shape | Contents |
|---|---|---|
| `velocity_arr.npy` | (Ns, Nt, Nx) | particle velocity |
| `stress_arr.npy` | (Ns, Nt, Nx) | shear stress |
| `Vs_profile_arr.npy` | (Ns, Nx) | shear-wave velocity profile |
| `base_excitation_arr.npy` | (Ns, Nt) | incident base motion |
| `time_arr.npy` | (1, Nt) | time grid in seconds |

Here Ns is the number of profiles, Nt the number of time levels (Δt = 0.005 s) and Nx the number of depth points.

## Cases

| Case | Depth | Nx | Profiles | Training interval | Evaluation window | FNO modes |
|---|---|---|---|---|---|---|
| `deep_0.5hz` | 280 m | 281 | 500 | [0, 4) s | [0, 8] s | 24 |
| `deep_3.5hz` | 280 m | 281 | 500 | [0, 2) s | [0, 4] s | 32 |
| `shallow_3.5hz` | 50 m | 201 | 500 | [0, 1) s | [0, 2] s | 32 |
| `shallow_6hz` | 50 m | 201 | 1000 | [0, 0.5) s | [0, 1.5] s | 32 |

All cases use five hidden layers of width 128 and a latent size of 100 in the branch and trunk networks, an FNO with four Fourier blocks of width 64, batch size 64, 300,000 training iterations, and AdamW with an initial learning rate of 10⁻³ decayed by a factor of 0.95 every 5,000 iterations. The settings of each case are in `tidon_fno/cases.py`.

## Usage

The three scripts are run the same way for every case; only `--case` and the paths change. The example below is for the shallow profile with 3.5 Hz excitation.

**1. Training.** Training pairs are drawn from all profiles over the training interval, and a random 20% of the pairs is held out to select the best checkpoint.

```bash
python train.py \
    --case shallow_3.5hz \
    --data_dir /path/to/Shallow_Profile_3.5Hz_Fine_dx \
    --output_dir results/shallow_3.5hz
```

This writes `main_best_params.pkl`, `corr_best_params.pkl`, `config.json`, `loss_history.npz` and `loss_plot.pdf` to the output folder. The training window, number of iterations, batch size and noise scale can be changed with `--end_tidx`, `--epochs`, `--batch_size` and `--noise_scale`.

**2. Rollout.**

```bash
python inference.py \
    --case shallow_3.5hz \
    --data_dir /path/to/Shallow_Profile_3.5Hz_Fine_dx \
    --ckpt_dir results/shallow_3.5hz \
    --output results/shallow_3.5hz/predictions.npz
```

By default the rollout covers the evaluation window of the case; use `--t_end` to change it. The output file holds the predicted and reference velocities in min-max scaled form, together with the scaling parameters needed to restore physical units.

**3. Errors.**

```bash
python evaluate.py \
    --case shallow_3.5hz \
    --predictions results/shallow_3.5hz/predictions.npz \
    --csv results/shallow_3.5hz/errors.csv
```

This prints the mean and median peak-normalized RMSE over the full evaluation window and over the extrapolation interval, and the profiles with the lowest, near-median and highest error.

## Error metric

For each profile, A is the largest absolute reference velocity over all depths and time levels in the evaluation window [0, T]. The full-window error is the root-mean-square difference between predicted and reference velocity over [0, T], divided by A. The extrapolation error uses the same A but averages only over [T_tr, T]. Both are computed after restoring the velocities to physical units and are reported as percentages.

## Citation

```bibtex
@article{nayak2026temporal,
  title   = {Temporal Extrapolation of Elastic Seismic Wave Propagation in Layered Media Using Neural Operators},
  author  = {Nayak, Dibyajyoti and Pu, Yuze and Mohammadi, Kami and Goswami, Somdatta},
  journal = {arXiv preprint arXiv:2611.25130},
  year    = {2026}
}
```

## License

This project is released under the Apache License 2.0. See [LICENSE](LICENSE).
