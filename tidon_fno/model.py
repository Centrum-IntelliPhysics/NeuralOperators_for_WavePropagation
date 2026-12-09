"""TI-DeepONet with an FNO residual corrector.

Branch input layout for one sample, with Nx depth points:

    [ stress(t), stress(t-1), velocity(t), velocity(t-1),
      forcing(t), forcing(t-1), time(t), time(t-1) ]      length 4*Nx + 4

The DeepONet predicts the velocity rate dv/dt at every depth point. One time
step advances v(t) with a fourth-order Runge-Kutta scheme built from four
DeepONet evaluations, and the FNO then adds a learned correction:

    v_hat(t+1) = RK4 step of v(t)
    v(t+1)     = v_hat(t+1) + FNO([v(t), v_hat(t+1), z])
"""

from typing import Sequence

import jax.numpy as jnp
from flax import linen as nn

from .models_DON import branch_net, trunk_net
from .models_fno import FNO1d


def add_fourier_features(inputs, num_frequencies=20, max_freq=20):
    x = inputs[:, 0:1]
    freqs = jnp.pi * jnp.linspace(1, max_freq, num_frequencies).reshape(1, -1)
    x_feat = jnp.concatenate([jnp.sin(freqs * x), jnp.cos(freqs * x)], axis=-1)
    return jnp.concatenate([inputs, x_feat], axis=-1)


class WaveletAct(nn.Module):
    """Trainable activation w1*sin(omega*x) + w2*cos(omega*x)."""
    init_w1: float = 1.0
    init_w2: float = 1.0
    init_omega: float = jnp.pi

    @nn.compact
    def __call__(self, x):
        w1 = self.param('w1', nn.initializers.constant(self.init_w1), (1,))
        w2 = self.param('w2', nn.initializers.constant(self.init_w2), (1,))
        omega = self.param('omega', nn.initializers.constant(self.init_omega), (1,))
        return w1 * jnp.sin(omega * x) + w2 * jnp.cos(omega * x)


class DeepONet(nn.Module):
    """Multi-branch DeepONet for the velocity rate.

    The parameter names match the checkpoints produced by the original
    training scripts, so existing main_best_params.pkl files load directly.
    """
    branch_net_config: Sequence[int]
    trunk_net_config: Sequence[int]
    use_Fourier_feat: bool = True
    output_dim: int = 1
    nx: int = 0  # number of depth points

    def setup(self):
        self.stress_branch_net = branch_net(self.branch_net_config, activation=nn.gelu)
        self.velocity_branch_net = branch_net(self.branch_net_config, activation=nn.gelu)
        self.excitation_branch_net = branch_net(self.branch_net_config, activation=nn.gelu)
        self.time_branch_net = branch_net(self.branch_net_config, activation=nn.gelu)
        self.trunk_net = trunk_net(self.trunk_net_config, activation=WaveletAct())

    @nn.compact
    def __call__(self, x_branch, x_trunk):
        Nx = self.nx

        if self.use_Fourier_feat:
            x_trunk = add_fourier_features(x_trunk)

        stress_t   = x_branch[..., :Nx]
        stress_tm1 = x_branch[..., Nx:2*Nx]
        vel_t      = x_branch[..., 2*Nx:3*Nx]
        vel_tm1    = x_branch[..., 3*Nx:4*Nx]
        exc_t      = x_branch[..., 4*Nx:4*Nx+1]
        exc_tm1    = x_branch[..., 4*Nx+1:4*Nx+2]
        time_t     = x_branch[..., 4*Nx+2:4*Nx+3]
        time_tm1   = x_branch[..., 4*Nx+3:4*Nx+4]

        stress_input = jnp.concatenate([stress_t, stress_tm1], axis=-1)
        vel_input    = jnp.concatenate([vel_t, vel_tm1], axis=-1)
        exc_input    = jnp.concatenate([exc_t, exc_tm1], axis=-1)
        time_input   = jnp.concatenate([time_t, time_tm1], axis=-1)

        stress_branch_out = self.stress_branch_net(stress_input)
        vel_branch_out    = self.velocity_branch_net(vel_input)
        exc_branch_out    = self.excitation_branch_net(exc_input)
        time_branch_out   = self.time_branch_net(time_input)

        # Fusion of the branch outputs
        combined = jnp.concatenate([
            stress_branch_out * vel_branch_out + exc_branch_out,
            time_branch_out
        ], axis=-1)
        resultant_branch_out = nn.Dense(self.branch_net_config[-1])(combined)

        trunk_out = self.trunk_net(x_trunk)
        bias = self.param('bias', nn.initializers.zeros, (1,))

        inner_product = jnp.einsum('ik,jk->ij', resultant_branch_out, trunk_out)
        inner_product += bias
        return inner_product


def build_models(cfg, nx):
    """Create the DeepONet and FNO modules for a case."""
    layers = [cfg["hidden_width"]] * cfg["hidden_layers"] + [cfg["latent_size"]]
    deeponet = DeepONet(layers, layers, nx=nx)
    fno = FNO1d(
        in_channels=3,
        out_channels=1,
        modes=cfg["fno_modes"],
        width=cfg["fno_width"],
        n_blocks=cfg["fno_blocks"],
        activation=nn.activation.gelu,
    )
    return deeponet, fno


def tidon_fno_step(main_model_fn, corr_model_fn, main_params, corr_params,
                   branch_inputs, trunk_inputs, spatial_grid, nx, dt):
    """Advance the velocity by one time step.

    Returns the corrected velocity v(t+1) and the uncorrected RK4 prediction.
    Stress and forcing are held at their values at t and t-1 in all four
    Runge-Kutta stages; only the velocity and the time input change.
    """
    Nx = nx
    stress_curr  = branch_inputs[..., :Nx]
    stress_prev  = branch_inputs[..., Nx:2*Nx]
    vel_curr     = branch_inputs[..., 2*Nx:3*Nx]
    vel_prev     = branch_inputs[..., 3*Nx:4*Nx]
    forcing_curr = branch_inputs[..., 4*Nx:4*Nx+1]
    forcing_prev = branch_inputs[..., 4*Nx+1:4*Nx+2]
    time_curr    = branch_inputs[..., 4*Nx+2:4*Nx+3]
    time_prev    = branch_inputs[..., 4*Nx+3:4*Nx+4]

    batch_size = branch_inputs.shape[0]

    # RK4 prediction
    k1 = main_model_fn(main_params, branch_inputs, trunk_inputs)

    vel_k2 = vel_curr + 0.5 * dt * k1
    u_k2 = jnp.concatenate([stress_curr, stress_prev, vel_k2, vel_prev,
                            forcing_curr, forcing_prev, time_curr + 0.5*dt, time_prev], axis=-1)
    k2 = main_model_fn(main_params, u_k2, trunk_inputs)

    vel_k3 = vel_curr + 0.5 * dt * k2
    u_k3 = jnp.concatenate([stress_curr, stress_prev, vel_k3, vel_prev,
                            forcing_curr, forcing_prev, time_curr + 0.5*dt, time_prev], axis=-1)
    k3 = main_model_fn(main_params, u_k3, trunk_inputs)

    vel_k4 = vel_curr + dt * k3
    u_k4 = jnp.concatenate([stress_curr, stress_prev, vel_k4, vel_prev,
                            forcing_curr, forcing_prev, time_curr + dt, time_prev], axis=-1)
    k4 = main_model_fn(main_params, u_k4, trunk_inputs)

    v_pred = vel_curr + (dt / 6) * (k1 + 2*k2 + 2*k3 + k4)

    # FNO correction: [v(t), v_hat(t+1), z] -> correction(t+1)
    z_grid = jnp.tile(spatial_grid[None, :], (batch_size, 1))
    fno_input = jnp.stack([vel_curr, v_pred, z_grid], axis=1)
    error_pred = corr_model_fn(corr_params, fno_input).squeeze(1)

    return v_pred + error_pred, v_pred
