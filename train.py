#!/usr/bin/env python
"""Train TI-DeepONet with FNO correction for one case.

Example:
    python train.py --case shallow_3.5hz \
        --data_dir /path/to/Shallow_Profile_3.5Hz_Fine_dx \
        --output_dir results/shallow_3.5hz

Training pairs are taken from all profiles over the training interval
[0, T_tr), and a random 20% of the pairs is held out to select the
checkpoint with the lowest held-out loss.
"""

import argparse
import json
import os

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optax
from tqdm import tqdm

from tidon_fno.cases import get_case
from tidon_fno.data import load_dataset
from tidon_fno.model import build_models, tidon_fno_step
from tidon_fno.utils_jax import save_model_params

# Time step used inside the RK4 update during training
TRAIN_DT = 0.005


def make_pairs(stress, velocity, excitation, time_grid):
    """Build (input, target) pairs with the two-time-level stencil.

    For every t = 1, ..., Nt-2 the input holds the fields at t and t-1 and the
    target is velocity(t+1). Pairs are stacked time level by time level.
    """
    Ns, Nt, Nx = stress.shape
    inputs, outputs = [], []
    for t in range(1, Nt - 1):
        inputs.append(jnp.concatenate([
            stress[:, t, :], stress[:, t-1, :],
            velocity[:, t, :], velocity[:, t-1, :],
            excitation[:, t, :], excitation[:, t-1, :],
            time_grid[:, t, :], time_grid[:, t-1, :],
        ], axis=-1))
        outputs.append(velocity[:, t+1, :])
    return jnp.concatenate(inputs, axis=0), jnp.concatenate(outputs, axis=0)


def set_plot_style():
    plt.rcParams.update({
        "xtick.labelsize": 12, "ytick.labelsize": 12,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.size": 6, "ytick.major.size": 6,
        "xtick.minor.size": 3.5, "ytick.minor.size": 3.5,
        "axes.labelsize": 14, "legend.fontsize": 12,
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True,
                        choices=["deep_0.5hz", "deep_3.5hz", "shallow_3.5hz", "shallow_6hz"])
    parser.add_argument("--data_dir", required=True, help="folder holding the case's .npy files")
    parser.add_argument("--output_dir", required=True, help="where checkpoints and logs are written")
    parser.add_argument("--end_tidx", type=int, default=None, help="override the training window (time levels)")
    parser.add_argument("--epochs", type=int, default=None, help="override the number of training iterations")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--noise_scale", type=float, default=None, help="initial std of the input-velocity noise")
    args = parser.parse_args()

    cfg = get_case(args.case)
    for k in ("end_tidx", "epochs", "batch_size", "noise_scale"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    if cfg["noise_scale"] is None:
        parser.error(f"--noise_scale must be given for case '{args.case}'")

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    print("Configuration:", json.dumps(cfg, indent=2))

    np.random.seed(cfg["seed"])
    key = jax.random.PRNGKey(cfg["seed"])

    # ------------------------------------------------------------------ data
    data = load_dataset(args.data_dir)
    end_tidx = cfg["end_tidx"]
    velocity = data["velocity"][:, :end_tidx, :]
    stress = data["stress"][:, :end_tidx, :]
    excitation = data["excitation"][:, :end_tidx]
    tspan = data["tspan"][:end_tidx]

    Ns, Nt, Nx = velocity.shape
    print(f"Profiles: {Ns}, training time levels: {Nt}, depth points: {Nx}")
    print(f"Training interval: [{float(tspan[0]):.4f}, {float(tspan[-1]):.4f}] s")

    time_grid = jnp.tile(tspan, (Ns, 1))[..., None]
    excitation = excitation[..., None]

    input_net, output_net = make_pairs(stress, velocity, excitation, time_grid)
    del velocity, stress, excitation, time_grid

    # 80/20 split of the pairs; the 20% is used only for checkpoint selection
    Ntrain = int(0.8 * input_net.shape[0])
    perm = jax.random.permutation(jax.random.PRNGKey(0), input_net.shape[0])
    branch_train, outputs_train = input_net[perm[:Ntrain]], output_net[perm[:Ntrain]]
    branch_val, outputs_val = input_net[perm[Ntrain:]], output_net[perm[Ntrain:]]
    del input_net, output_net
    print(f"Training pairs: {branch_train.shape[0]}, held-out pairs: {branch_val.shape[0]}")

    grid = jnp.linspace(0, 1, Nx)[:, jnp.newaxis]   # trunk input
    spatial_grid = grid[:, 0]                       # FNO depth channel

    # ---------------------------------------------------------------- models
    model, corr_model = build_models(cfg, Nx)
    main_model_fn = jax.jit(model.apply)
    corr_model_fn = jax.jit(corr_model.apply)

    key1, key2 = jax.random.split(key)
    main_params = model.init(key1, branch_train[0:1, ...], grid[0:1, ...])
    corr_params = corr_model.init(key2, jnp.zeros((1, 3, Nx)))

    n_main = sum(x.size for x in jax.tree_util.tree_leaves(main_params))
    n_corr = sum(x.size for x in jax.tree_util.tree_leaves(corr_params))
    print(f"Trainable parameters: TI-DeepONet {n_main:,}, FNO {n_corr:,}, total {n_main + n_corr:,}")

    lr = optax.exponential_decay(init_value=cfg["lr_init"],
                                 transition_steps=cfg["lr_transition_steps"],
                                 decay_rate=cfg["lr_decay_rate"])
    main_optimizer = optax.adamw(learning_rate=lr, weight_decay=cfg["weight_decay"])
    corr_optimizer = optax.adamw(learning_rate=lr, weight_decay=cfg["weight_decay"])
    main_opt_state = main_optimizer.init(main_params)
    corr_opt_state = corr_optimizer.init(corr_params)

    @jax.jit
    def loss_fn(main_params, corr_params, branch_inputs, trunk_inputs, gt_outputs):
        v_refined, _ = tidon_fno_step(main_model_fn, corr_model_fn, main_params, corr_params,
                                      branch_inputs, trunk_inputs, spatial_grid, Nx, TRAIN_DT)
        mse_loss = jnp.mean(jnp.square(v_refined - gt_outputs))
        l2_err = jnp.linalg.norm(v_refined - gt_outputs) / (jnp.linalg.norm(gt_outputs) + 1e-9)
        return mse_loss, l2_err

    @jax.jit
    def update(main_params, corr_params, branch_inputs, trunk_inputs, gt_outputs,
               main_opt_state, corr_opt_state, key, noise_scale):
        # Gaussian noise on velocity(t) for robustness during rollout
        vel_noise = jax.random.normal(key, (branch_inputs.shape[0], Nx)) * noise_scale
        branch_inputs_noisy = branch_inputs.at[..., 2*Nx:3*Nx].add(vel_noise)

        (loss, l2_err), (main_grads, corr_grads) = jax.value_and_grad(
            loss_fn, argnums=(0, 1), has_aux=True
        )(main_params, corr_params, branch_inputs_noisy, trunk_inputs, gt_outputs)

        main_updates, main_opt_state = main_optimizer.update(main_grads, main_opt_state, main_params)
        corr_updates, corr_opt_state = corr_optimizer.update(corr_grads, corr_opt_state, corr_params)
        main_params = optax.apply_updates(main_params, main_updates)
        corr_params = optax.apply_updates(corr_params, corr_updates)
        return main_params, corr_params, main_opt_state, corr_opt_state, loss, l2_err

    # -------------------------------------------------------------- training
    num_epochs, batch_size = cfg["epochs"], cfg["batch_size"]
    train_hist, val_hist = [], []
    min_val_loss, min_val_l2 = jnp.inf, jnp.inf

    for epoch in tqdm(range(num_epochs), desc="Training"):
        epoch_key = jax.random.PRNGKey(epoch)
        batch_idx = jax.random.permutation(epoch_key, branch_train.shape[0])[:batch_size]

        # Noise std decays linearly to 20% of its initial value over the first 80% of training
        noise_curr = cfg["noise_scale"] * max(0.2, 1 - epoch / (0.8 * num_epochs))

        main_params, corr_params, main_opt_state, corr_opt_state, loss, _ = update(
            main_params, corr_params, branch_train[batch_idx], grid, outputs_train[batch_idx],
            main_opt_state, corr_opt_state, epoch_key, noise_curr)
        train_hist.append(float(loss))

        val_loss, val_l2 = loss_fn(main_params, corr_params, branch_val, grid, outputs_val)
        val_hist.append(float(val_loss))

        if val_loss < min_val_loss:
            save_model_params(main_params, path=args.output_dir, filename="main_best_params.pkl")
            save_model_params(corr_params, path=args.output_dir, filename="corr_best_params.pkl")
            min_val_loss = val_loss
        if val_l2 < min_val_l2:
            min_val_l2 = val_l2

        if epoch % 500 == 0:
            print(f"Epoch: {epoch}, train_loss: {loss:.6e}, test_loss: {val_loss:.6e}, "
                  f"best_test_loss: {min_val_loss:.6e}, best_test_l2_err: {min_val_l2:.6e}")

    np.savez(os.path.join(args.output_dir, "loss_history.npz"),
             train_loss=np.array(train_hist), heldout_loss=np.array(val_hist))

    set_plot_style()
    fig, ax = plt.subplots(dpi=130)
    ax.semilogy(train_hist, label="Train loss")
    ax.semilogy(val_hist, label="Held-out loss")
    ax.set_xlabel("Iterations")
    ax.set_ylabel("Loss")
    ax.minorticks_on()
    ax.grid(which="major", linestyle="-", alpha=0.6)
    ax.grid(which="minor", linestyle="--", alpha=0.3)
    ax.legend(loc="best")
    fig.savefig(os.path.join(args.output_dir, "loss_plot.pdf"), dpi=300, bbox_inches="tight")
    print("Training complete.")


if __name__ == "__main__":
    main()
