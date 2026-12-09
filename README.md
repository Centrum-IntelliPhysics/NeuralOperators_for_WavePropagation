# Temporal Extrapolation of Elastic Seismic Wave Propagation in Layered Media Using Neural Operators

Code for the paper:

> D. Nayak, Y. Pu, K. Mohammadi, S. Goswami. *Temporal Extrapolation of Elastic Seismic Wave Propagation in Layered Media Using Neural Operators.* arXiv:2611.25130, 2026. [[arXiv]](https://arxiv.org/abs/2611.25130)

The framework predicts the velocity field of vertically propagating, horizontally polarized shear (SH) waves in four-layer soil columns, including at times beyond the interval seen in training. A time-integrator-embedded Deep Operator Network (TI-DeepONet) learns the velocity rate and advances the velocity with a fourth-order Runge-Kutta step. A Fourier Neural Operator (FNO) then adds a learned correction to the predicted field. The two networks are trained together.

Prediction starts from the reference velocity at the first two time levels and continues step by step, feeding back its own velocity predictions. The reference stress fields and the prescribed base forcing are supplied at every step, including beyond the training interval.

## Repository structure

```
.
├── train.py              # training for any of the four cases
├── inference.py          # step-by-step rollout of a trained model
├── evaluate.py           # peak-normalized RMSE, as reported in Table 3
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
