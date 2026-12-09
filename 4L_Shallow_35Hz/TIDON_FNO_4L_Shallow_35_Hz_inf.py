#!/usr/bin/env python
# coding: utf-8

import os, sys, pickle
import jax, jaxlib
import jax.numpy as jnp
import matplotlib.pyplot as plt
import scipy
from scipy.io import loadmat
import numpy as np

import flax
from flax import linen as nn
import optax
from sklearn.model_selection import train_test_split
from typing import Callable, Sequence

from tqdm import tqdm

import time
from models_DON import branch_net, trunk_net
from models_fno import *
from utils_jax import *

seed = 42
print("Seed: ", seed)
np.random.seed(seed)
key = jax.random.PRNGKey(seed)

def add_fourier_features(inputs, num_frequencies=20, max_freq=20):
    x = inputs[:, 0:1]
    freqs = jnp.pi * jnp.linspace(1, max_freq, num_frequencies).reshape(1, -1)
    x_feat = jnp.concatenate([jnp.sin(freqs * x), jnp.cos(freqs * x)], axis=-1)
    return jnp.concatenate([inputs, x_feat], axis=-1)

class WaveletAct(nn.Module):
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

    branch_net_config: Sequence[int]
    trunk_net_config: Sequence[int]
    use_Fourier_feat: bool = True
    output_dim: int = 1

    def setup(self):
        self.stress_branch_net = branch_net(self.branch_net_config, activation=nn.gelu)
        self.velocity_branch_net = branch_net(self.branch_net_config, activation=nn.gelu)
        self.excitation_branch_net = branch_net(self.branch_net_config, activation=nn.gelu)
        self.time_branch_net = branch_net(self.branch_net_config, activation=nn.gelu)
        self.trunk_net = trunk_net(self.trunk_net_config, activation=WaveletAct())
    
    @nn.compact
    def __call__(self, x_branch, x_trunk):
        
        if self.use_Fourier_feat:
            #Encode x_trunk into fourier features
            x_trunk = add_fourier_features(x_trunk)

        # Slicing
        stress_t   = x_branch[..., :Nx]
        stress_tm1 = x_branch[..., Nx:2*Nx]
        vel_t      = x_branch[..., 2*Nx:3*Nx]
        vel_tm1    = x_branch[..., 3*Nx:4*Nx]
        exc_t      = x_branch[..., 4*Nx:4*Nx+1]
        exc_tm1    = x_branch[..., 4*Nx+1:4*Nx+2]
        time_t     = x_branch[..., 4*Nx+2:4*Nx+3]
        time_tm1   = x_branch[..., 4*Nx+3:4*Nx+4]

        # Concatenate t and t-1 for each branch
        stress_input = jnp.concatenate([stress_t, stress_tm1], axis=-1)
        vel_input    = jnp.concatenate([vel_t, vel_tm1], axis=-1)
        exc_input    = jnp.concatenate([exc_t, exc_tm1], axis=-1)
        time_input   = jnp.concatenate([time_t, time_tm1], axis=-1)

        # Pass through the same branch nets
        stress_branch_out = self.stress_branch_net(stress_input)
        vel_branch_out    = self.velocity_branch_net(vel_input)
        exc_branch_out    = self.excitation_branch_net(exc_input)
        time_branch_out   = self.time_branch_net(time_input)

        # Combine all branch outputs with time
        combined = jnp.concatenate([
            stress_branch_out * vel_branch_out + exc_branch_out,
            time_branch_out
        ], axis=-1)
        
        # Final MLP to learn time interaction
        resultant_branch_out = nn.Dense(self.branch_net_config[-1])(combined)
        
        #Get trunk output
        trunk_out = self.trunk_net(x_trunk)
        
        #Initialize bias
        bias = self.param('bias', nn.initializers.zeros, (1,))  
        
        inner_product = jnp.einsum('ik,jk->ij', resultant_branch_out, trunk_out)
        
        #Add bias
        inner_product += bias 
        
        return inner_product

#DeepONet settings
latent_vector_size = 100

branch_network_layer_sizes = [128]*5 + [latent_vector_size]
trunk_network_layer_sizes = [128]*5 + [latent_vector_size]

model = DeepONet(branch_network_layer_sizes, trunk_network_layer_sizes)
print(f"TI-DON Model: {model}")
main_model_fn = jax.jit(model.apply)

# FNO Correction Network
# Input: [v(t), v̂(t+1), z] → 3 channels
# Output: ε(t+1) → 1 channel
corr_model = FNO1d(
    in_channels=3,  # Changed from 2 to 3
    out_channels=1,
    modes=32,    #Earlier this was 16
    width=64,
    n_blocks=4,
    activation=nn.activation.gelu
)
print(f"FNO correction Model: {corr_model}")
corr_model_fn = jax.jit(corr_model.apply)

#Load the best model params
tend=100
filepath = f"TI_DON_FNO_for_paper/4L_Shallow_35_Hz_Fine_dx/noise0.003_bs64_2026-08-13_17-04-18_29822875_endTidx_100"

print("Sourcing best model params from the below filepath:")
print(filepath)

best_params_tidon = load_model_params(filepath, "main_best_params.pkl")
best_params_fno = load_model_params(filepath, "corr_best_params.pkl")

#Once again, read the datasets for input excitation and velocity field
#Create the excitations, velocity field and stress field ground truth datasets

base_path = \
    "/home/dnayak2/data_sgoswam4/Dibya/Datasets/1D_viscoelastic_wave_finalized_for_paper/Shallow_Profile_3.5Hz_Fine_dx/"

print("Reading the datasets")

#Read the stress, velocity, excitation, and Vs_profile fields - 3rd DOG excitation profile
velocity = jnp.load(os.path.join(base_path, "velocity_arr.npy"))
stress = jnp.load(os.path.join(base_path, "stress_arr.npy"))

Vs_profile_arr = jnp.load(os.path.join(base_path, "Vs_profile_arr.npy"))
base_excitation = jnp.load(os.path.join(base_path, "base_excitation_arr.npy"))

#Calculate time-dependent forcing per sample
excitation_lst = []
rho = 2000
for k in range(base_excitation.shape[0]):
    Cs = np.max(Vs_profile_arr[k,:])
    f = 2 * rho * Cs * base_excitation[k,:] 
    excitation_lst.append(f)

#Construct the final time-dependent forcing array
excitation = jnp.array(excitation_lst)
full_tend_idx = excitation.shape[-1]

#Printing the shapes
print(f"Shape of velocity field array: {velocity.shape}")
print(f"Shape of stress field array: {stress.shape}")
print(f"Shape of forcing funtion array: {excitation.shape}")
print(f"Total timesteps in the dataset: {full_tend_idx}")

vanilla_normalize = True

if vanilla_normalize:
    excitation, scaling_params_exc = normalize_inputs(excitation, scaling="min_max")
    velocity, scaling_params_vel = normalize_outputs(velocity, scaling="min_max")
    stress, scaling_params_stress = normalize_outputs(stress, scaling="min_max")
    print("Vanilla kind of data scaling done")
else:
    print("Proceeding without normalization")

#Load the time grid
tspan = (jnp.load(os.path.join(base_path, "time_arr.npy")))[0]     #1600 timesteps: [0, 7.995]
dt_val = tspan[1]-tspan[0]
print(f"Numerical dt value: {dt_val}")
print("Total temporal domain:")
print("\n")
print(tspan)

#For now, we focus on first 800 timesteps: 0.005 * 800 = 4 secs
#Total timesteps: 1600 - until 8 secs
# end_tidx = len(tspan)

end_tidx = int(3.0/dt_val)

print(f"End temporal index of inference: {end_tidx}")
excitation = excitation[:, :end_tidx]
velocity = velocity[:, :end_tidx, :]
stress = stress[:, :end_tidx, :]
tspan = tspan[:end_tidx]

Ns, Nt, Nx = velocity.shape
print(f"Excitation: {excitation.shape}, Velocity: {velocity.shape}, Stress: {stress.shape}")

#Form branch and trunk inputs train
grid = jnp.linspace(0, 1, Nx)[:, jnp.newaxis]  # (Nx, 1) - for DeepONet trunk
trunk_inputs_test = grid
spatial_grid = grid[:, 0]  # (Nx,) - for FNO
print(f"Using PHYSICAL time: tspan range [{tspan[0]:.4f}, {tspan[-1]:.4f}], dt={dt_val:.6f}")

time_grid = jnp.tile(tspan, (Ns, 1))

#Add extra sensor loc dimension to excitation and time_grid
excitation = excitation[..., None]
time_grid = time_grid[..., None]
print(f"Time_grid: {time_grid.shape}, Excitation: {excitation.shape}")


def rollout_inference_all(params_tidon, params_fno,
                          main_model_fn, corr_model_fn, stress, velocity_t0, velocity_t1, 
                          excitation, time_grid, dt=0.005):
    """
    Rollout starting from t=1, predicting t=2 onwards.
    
    velocity_t0: v(0) from ground truth - shape (Ns, Nx)
    velocity_t1: v(1) from ground truth - shape (Ns, Nx)
    """
    Ns, Nt, Nx = stress.shape

    # Initialize with ground truth
    pred_vels = [velocity_t0, velocity_t1]
    vel_curr = velocity_t1  # v(1)
    vel_prev = velocity_t0  # v(0)

    rough_vels = [velocity_t0, velocity_t1]  # For storing uncorrected RK4 predictions if needed
    # Start from t=1, predict t=2 onwards
    for t in range(1, Nt - 1):

        stress_t     = stress[:, t, :]
        stress_prev  = stress[:, t-1, :]
        forcing_t    = excitation[:, t, :]
        forcing_prev = excitation[:, t-1, :]
        time_t       = time_grid[:, t, :]
        time_tm1     = time_grid[:, t-1, :]

        # --------- Build full input (t and t-1) ---------- #
        u_curr = jnp.concatenate([
            stress_t, stress_prev,
            vel_curr, vel_prev,
            forcing_t, forcing_prev,
            time_t, time_tm1 
        ], axis=-1)

        # --------- RK4 integration ---------- #
        k1 = main_model_fn(params_tidon, u_curr, trunk_inputs_test)

        vel_input_k2 = vel_curr + 0.5 * dt * k1
        t2 = time_t + 0.5*dt
        u_k2 = jnp.concatenate([
            stress_t, stress_prev,
            vel_input_k2, vel_prev,
            forcing_t, forcing_prev,
            t2, time_tm1
        ], axis=-1)
        k2 = main_model_fn(params_tidon, u_k2, trunk_inputs_test)

        vel_input_k3 = vel_curr + 0.5 * dt * k2
        t3 = time_t + 0.5*dt
        u_k3 = jnp.concatenate([
            stress_t, stress_prev,
            vel_input_k3, vel_prev,
            forcing_t, forcing_prev,
            t3, time_tm1
        ], axis=-1)
        k3 = main_model_fn(params_tidon, u_k3, trunk_inputs_test)

        vel_input_k4 = vel_curr + dt * k3
        t4 = time_t + dt
        u_k4 = jnp.concatenate([
            stress_t, stress_prev,
            vel_input_k4, vel_prev,
            forcing_t, forcing_prev,
            t4, time_tm1
        ], axis=-1)
        k4 = main_model_fn(params_tidon, u_k4, trunk_inputs_test)

        vel_next = vel_curr + (dt/6.0) * (k1 + 2*k2 + 2*k3 + k4)
        
        # === FNO CORRECTION: [v(t), v̂(t+1), z] → ε(t+1) === #
        z_grid = jnp.tile(spatial_grid[None, :], (Ns, 1))
        fno_input = jnp.stack([vel_curr, vel_next, z_grid], axis=1)

        error_pred = corr_model_fn(params_fno, fno_input)
        error_pred = error_pred.squeeze(1)

        # === REFINED OUTPUT === #
        vel_refined_next = vel_next + error_pred

        pred_vels.append(vel_refined_next)
        rough_vels.append(vel_next)

        # shift history
        vel_prev = vel_curr
        vel_curr = vel_refined_next

    return jnp.stack(pred_vels, axis=1), jnp.stack(rough_vels, axis=1)

start_time = time.time()
# Run rollout for all Ns samples
pred_vel_all, rough_vel_all = rollout_inference_all(
    best_params_tidon,
    best_params_fno,
    main_model_fn,
    corr_model_fn,
    stress,
    velocity[:, 0, :],  # v(0) ground truth
    velocity[:, 1, :],  # v(1) ground truth
    excitation,
    time_grid,
    dt=dt_val
)
end_time = time.time()
print(f"Inference complete for {pred_vel_all.shape[0]} samples in {end_time-start_time:.4f} secs")

print(f"Predicted velocity field: {pred_vel_all.shape}")
print(f"Rough velocity field: {rough_vel_all.shape}")

err = np.abs(pred_vel_all - velocity)
zspan = np.linspace(0, 50, Nx)

# Define training/extrapolation boundary
train_end_idx = tend
train_end_time = tend*dt_val

# for idx in sorted_idx[:3]:
# sorted_idx = np.random.choice(np.arange(pred_vel_all.shape[0]), size=3, replace=True)

per_sample_l2 = (np.linalg.norm(pred_vel_all - velocity, axis=(1,2)) /
                 np.linalg.norm(velocity, axis=(1,2)))
sorted_idx = np.argsort(per_sample_l2)[-3:]   # 3 worst samples

print(f"Sorted indices: {sorted_idx}")
num_samples = len(sorted_idx[:3])

# Plot surface motion (at z=280)
fig, axes = plt.subplots(num_samples, 3, figsize=(10, 8))

for row, idx in enumerate(sorted_idx[:3]):
    ax1, ax2, ax3 = axes[row]

    # Excitation - squeeze the extra dimension
    ax1.plot(tspan, excitation[idx, :, 0], color='blue')
    ax1.set_xlabel("t", fontsize=12)
    ax1.set_ylabel("f(t)", fontsize=12)
    ax1.set_title("Excitation", fontsize=14)
    # Add shaded regions for excitation
    ax1.axvspan(0, train_end_time, alpha=0.2, color='green', label='Training')
    ax1.axvspan(train_end_time, tspan[-1], alpha=0.2, color='red', label='Extrapolation')
    ax1.axvline(x=train_end_time, color='black', linestyle='--', linewidth=1.5)

    # Surface motion - Prediction vs Ground Truth (at last z index)
    surface_pred = pred_vel_all[idx, :, -1]  # Last z index
    surface_truth = velocity[idx, :, -1]      # Last z index
    
    ax2.plot(tspan, surface_pred, 'r-', label='TI-DON-FNO Prediction', linewidth=2)
    ax2.plot(tspan, surface_truth, 'b--', label='Ground Truth', linewidth=2)
    ax2.set_xlabel("t", fontsize=12)
    ax2.set_ylabel("Velocity", fontsize=12)
    ax2.set_title("Surface Motion", fontsize=14)
    # Add shaded regions for surface motion
    ax2.axvspan(0, train_end_time, alpha=0.2, color='green', label='Training')
    ax2.axvspan(train_end_time, tspan[-1], alpha=0.2, color='red', label='Extrapolation')
    ax2.axvline(x=train_end_time, color='black', linestyle='--', linewidth=1.5)
    # ax2.legend(loc='upper right', fontsize=8)
    ax2.grid(True, alpha=0.3)

    # Percentage Error - Normalized by max amplitude
    max_amplitude = np.max(np.abs(surface_truth))
    normalized_error_pct = 100 * np.abs(surface_pred - surface_truth) / max_amplitude

    ax3.plot(tspan, normalized_error_pct, 'purple', linewidth=2)
    ax3.set_xlabel("t", fontsize=12)
    ax3.set_ylabel("Error (%)", fontsize=12)
    ax3.set_title("Relative Error (% of Peak)", fontsize=14)

    # Add shaded regions
    ax3.axvspan(0, train_end_time, alpha=0.2, color='green', label='Training')
    ax3.axvspan(train_end_time, tspan[-1], alpha=0.2, color='red', label='Extrapolation')
    ax3.axvline(x=train_end_time, color='black', linestyle='--', linewidth=1.5)
    ax3.grid(True, alpha=0.3)

    # Row title
    ax1.text(-0.4, 0.5, f"Sample: {idx}", transform=ax1.transAxes,
             fontsize=14, fontweight='bold', rotation=90,
             va='center', ha='center')

# Add a single legend for training/extrapolation regions at the top
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

region_legend_elements = [
    Patch(facecolor='green', alpha=0.3, label='Training Region'),
    Patch(facecolor='red', alpha=0.3, label='Extrapolation Region')
]

signal_legend_elements = [
    Line2D([0], [0], color='r', linestyle='-', linewidth=2, label='TI-DON-FNO Prediction'),
    Line2D([0], [0], color='b', linestyle='--', linewidth=2, label='Ground Truth')
]

all_legend_elements = signal_legend_elements + region_legend_elements
fig.legend(handles=all_legend_elements, loc='upper center', ncol=4, fontsize=10,
           bbox_to_anchor=(0.5, 1.02))

plt.tight_layout()
plt.subplots_adjust(top=0.90)  # Make room for one combined legend row
# plt.savefig(f"TI_DON_FNO_for_paper/4L_Shallow_35_Hz_Fine_dx/scaled_tidon_fno_{tend}_test.pdf", dpi=300, bbox_inches='tight')
plt.close()

#L2 error in velocity fields and surface motion (scaled)
l2_err_full = np.linalg.norm(pred_vel_all - velocity)/np.linalg.norm(velocity)
l2_err_surface = np.linalg.norm(pred_vel_all[...,-1] - velocity[...,-1])/np.linalg.norm(velocity[...,-1])

print(f"L2 error (scaled) for full velocity field: {l2_err_full}")
print(f"L2 error (scaled) for surface motion: {l2_err_surface}")

save_scaled = True

if save_scaled:
    np.savez(f"TI_DON_FNO_for_paper/4L_Shallow_35_Hz_Fine_dx/scaled_tidon_fno_{tend}_test_rerun.npz",
             pred_vel_all=pred_vel_all,
             velocity=velocity,
             rough_vel_all=rough_vel_all,
             tspan=tspan,
             excitation=excitation,
             scaling_params_vel=scaling_params_vel,
             scaling_params_exc=scaling_params_exc)
    print(f"Scaled predictions and related data saved to: ",
    f"TI_DON_FNO_for_paper/4L_Shallow_35_Hz_Fine_dx/scaled_tidon_fno_{tend}_test.npz")

#Unscale the predictions
min_val, max_val = scaling_params_vel['min'], scaling_params_vel['max']
pred_vel_all_unscaled = pred_vel_all * (max_val - min_val + 1e-8) + min_val
velocity_unscaled = velocity * (max_val - min_val + 1e-8) + min_val

#L2 error in velocity fields and surface motion (unscaled)
l2_err_full = np.linalg.norm(pred_vel_all_unscaled - velocity_unscaled)/np.linalg.norm(velocity_unscaled)
l2_err_surface = np.linalg.norm(pred_vel_all_unscaled[...,-1] - velocity_unscaled[...,-1])/  \
            np.linalg.norm(velocity_unscaled[...,-1])

print(f"L2 error (unscaled) for full velocity field: {l2_err_full}")
print(f"L2 error (unscaled) for surface motion: {l2_err_surface}")

per_sample_l2 = (np.linalg.norm(pred_vel_all - velocity, axis=(1,2)) /
                 np.linalg.norm(velocity, axis=(1,2)))
print("median:", np.median(per_sample_l2))
print("90th pct:", np.percentile(per_sample_l2, 90))
print("max:", per_sample_l2.max())
print("worst 10 samples:", np.argsort(per_sample_l2)[-10:])

print("Inference and evaluation completed.")