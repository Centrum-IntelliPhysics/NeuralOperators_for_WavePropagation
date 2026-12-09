#!/usr/bin/env python
"""Autoregressive rollout of a trained TI-DeepONet with FNO correction.

Example:
    python inference.py --case shallow_3.5hz \
        --data_dir /path/to/Shallow_Profile_3.5Hz_Fine_dx \
        --ckpt_dir results/shallow_3.5hz \
        --output results/shallow_3.5hz/predictions.npz

The rollout starts from the reference velocities at the first two time
levels. After that, predicted velocities are fed back, while the reference
stresses and the prescribed forcing are supplied at every step, including
beyond the training interval.
"""

import argparse
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

from tidon_fno.cases import get_case
from tidon_fno.data import load_dataset
from tidon_fno.model import build_models, tidon_fno_step
from tidon_fno.utils_jax import load_model_params


def rollout(main_model_fn, corr_model_fn, params_tidon, params_fno,
            stress, velocity_t0, velocity_t1, excitation, time_grid,
            trunk_inputs, spatial_grid, dt):
    """Predict velocity(t) for t = 2, ..., Nt-1 from the first two reference levels."""
    Ns, Nt, Nx = stress.shape
    pred_vels = [velocity_t0, velocity_t1]
    rough_vels = [velocity_t0, velocity_t1]
    vel_prev, vel_curr = velocity_t0, velocity_t1

    for t in range(1, Nt - 1):
        u_curr = jnp.concatenate([
            stress[:, t, :], stress[:, t-1, :],
            vel_curr, vel_prev,
            excitation[:, t, :], excitation[:, t-1, :],
            time_grid[:, t, :], time_grid[:, t-1, :],
        ], axis=-1)

        vel_refined_next, vel_next = tidon_fno_step(
            main_model_fn, corr_model_fn, params_tidon, params_fno,
            u_curr, trunk_inputs, spatial_grid, Nx, dt)

        pred_vels.append(vel_refined_next)
        rough_vels.append(vel_next)
        vel_prev, vel_curr = vel_curr, vel_refined_next

    return jnp.stack(pred_vels, axis=1), jnp.stack(rough_vels, axis=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True,
                        choices=["deep_0.5hz", "deep_3.5hz", "shallow_3.5hz", "shallow_6hz"])
    parser.add_argument("--data_dir", required=True, help="folder holding the case's .npy files")
    parser.add_argument("--ckpt_dir", required=True,
                        help="folder holding main_best_params.pkl and corr_best_params.pkl")
    parser.add_argument("--output", required=True, help="path of the .npz file to write")
    parser.add_argument("--t_end", type=float, default=None,
                        help="end of the rollout in seconds (default: the case's evaluation window)")
    args = parser.parse_args()

    cfg = get_case(args.case)
    t_end = cfg["t_eval"] if args.t_end is None else args.t_end

    data = load_dataset(args.data_dir)
    tspan = data["tspan"]
    dt_val = tspan[1] - tspan[0]

    # Number of time levels in [0, t_end], counted by index to avoid
    # floating-point comparisons on the time grid
    n_levels = min(int(round(t_end / float(dt_val))) + 1, tspan.shape[0])
    velocity = data["velocity"][:, :n_levels, :]
    stress = data["stress"][:, :n_levels, :]
    excitation = data["excitation"][:, :n_levels][..., None]
    tspan = tspan[:n_levels]

    Ns, Nt, Nx = velocity.shape
    print(f"Profiles: {Ns}, rollout time levels: {Nt}, depth points: {Nx}")
    print(f"Rollout window: [{float(tspan[0]):.4f}, {float(tspan[-1]):.4f}] s, dt = {float(dt_val):.6f}")

    time_grid = jnp.tile(tspan, (Ns, 1))[..., None]
    grid = jnp.linspace(0, 1, Nx)[:, jnp.newaxis]
    spatial_grid = grid[:, 0]

    model, corr_model = build_models(cfg, Nx)
    main_model_fn = jax.jit(model.apply)
    corr_model_fn = jax.jit(corr_model.apply)

    params_tidon = load_model_params(args.ckpt_dir, "main_best_params.pkl")
    params_fno = load_model_params(args.ckpt_dir, "corr_best_params.pkl")

    start = time.time()
    pred_vel, rough_vel = rollout(main_model_fn, corr_model_fn, params_tidon, params_fno,
                                  stress, velocity[:, 0, :], velocity[:, 1, :],
                                  excitation, time_grid, grid, spatial_grid, dt_val)
    pred_vel.block_until_ready()
    print(f"Rollout of {Ns} profiles took {time.time() - start:.2f} s")

    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)
    sp_vel = {k: (None if v is None else float(np.asarray(v))) for k, v in data["scaling_params_vel"].items()}
    sp_exc = {k: (None if v is None else float(np.asarray(v))) for k, v in data["scaling_params_exc"].items()}
    np.savez(args.output,
             pred_vel_all=np.asarray(pred_vel),
             velocity=np.asarray(velocity),
             rough_vel_all=np.asarray(rough_vel),
             tspan=np.asarray(tspan),
             excitation=np.asarray(excitation),
             scaling_params_vel=sp_vel,
             scaling_params_exc=sp_exc,
             case=args.case,
             end_tidx=cfg["end_tidx"])
    print(f"Predictions saved to {args.output} (velocities are min-max scaled; "
          f"see scaling_params_vel to restore physical units)")


if __name__ == "__main__":
    main()
