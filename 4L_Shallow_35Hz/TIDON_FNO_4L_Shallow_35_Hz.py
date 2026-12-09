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
import argparse

#Read arguments from command line
parser = argparse.ArgumentParser()
parser.add_argument('--exp_name', type=str, required=True)
parser.add_argument('--batch_size', type=int, default=128)
parser.add_argument('--noise_scale', type=float, default=0.002)
parser.add_argument('--epochs', type=int, default=200000)
parser.add_argument('--end_tidx', type=int, default=1500)
parser.add_argument('--output_dir', type=str, required=True)
args = parser.parse_args()

print("Program started...")
print(f"Experiment Name: {args.exp_name}")
print("Analyzing only for 3rd DOG excitation profile")
seed = 42
print("Seed: ", seed)
np.random.seed(seed)
key = jax.random.PRNGKey(seed)

#Create the excitations, velocity field and stress field ground truth datasets
base_path = \
    "/home/dnayak2/data_sgoswam4/Dibya/Datasets/1D_viscoelastic_wave_finalized_for_paper/Shallow_Profile_3.5Hz_Fine_dx/"
print(f"Base path: {base_path}")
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
dt = tspan[1]-tspan[0]
print(f"Numerical dt value: {dt}")
print("Total temporal domain:")
print("\n")
print(tspan)

#For now, we focus on first 800 timesteps: 0.005 * 800 = 4 secs
#Total timesteps: 1600 - until 8 secs
end_tidx = args.end_tidx
print(f"End temporal index of training: {end_tidx}")
excitation = excitation[:, :end_tidx]
velocity = velocity[:, :end_tidx, :]
stress = stress[:, :end_tidx, :]
#Truncating the training temporal domain
tspan = tspan[:end_tidx] 

Ns, Nt, Nx = velocity.shape
print(f"Excitation: {excitation.shape}, Velocity: {velocity.shape}, Stress: {stress.shape}")
print(f"Using PHYSICAL time: tspan range [{tspan[0]:.4f}, {tspan[-1]:.4f}], dt={tspan[1]-tspan[0]:.6f}")

time_grid = jnp.tile(tspan, (Ns, 1))

#Add extra sensor loc dimension to excitation and time_grid
excitation = excitation[..., None]
time_grid = time_grid[..., None]
print(f"Time_grid: {time_grid.shape}, Excitation: {excitation.shape}")
print("Training time grid considered:")
print("\n")
print(time_grid)


# =============================================================================
# NETWORK 2: Predicts velocity(t+1) from stress(t), velocity(t), excitation(t)
# =============================================================================

def prepare_network2_data(stress, velocity, excitation, time_grid,
                          init_timestep=0, end_timestep=None,
                          augment_ratio=0.0, noise_level=0.005):
    """
    Prepare network data with optional noise augmentation
    """
    Ns, Nt, Nx = stress.shape
    if end_timestep is None:
        end_timestep = Nt - 1

    input_list = []
    output_list = []

    # Create input-output pairs
    for t in range(init_timestep + 1, end_timestep):
        input_t = jnp.concatenate([
            stress[:, t, :],      # stress(t)   (Ns, Nx)
            stress[:, t-1, :],    # stress(t-1) (Ns, Nx)
            velocity[:, t, :],    # velocity(t) (Ns, Nx)
            velocity[:, t-1, :],  # velocity(t-1)   (Ns, Nx)
            excitation[:, t, :],  # excitation(t)   (Ns, 1)
            excitation[:, t-1, :],# excitation(t-1) (Ns, 1)
            time_grid[:, t, :],    # time(t)    (Ns, 1)
            time_grid[:,t-1, :]     # time(t-1)     (Ns, 1)
        ], axis=-1)
        
        output_t = velocity[:, t+1, :]      # velocity(t+1) (Ns, Nx)
        
        input_list.append(input_t)
        output_list.append(output_t)

    inputs = jnp.concatenate(input_list, axis=0)
    outputs = jnp.concatenate(output_list, axis=0)
    
    # Add noise augmentation if requested
    if augment_ratio > 0:
        print("Augmenting data with noisy samples")
        n_augment = int(augment_ratio * inputs.shape[0])
        aug_idx = jax.random.randint(jax.random.PRNGKey(42), (n_augment,), 0, inputs.shape[0])
        
        # Augment with noise on velocity(t)
        inputs_aug = inputs[aug_idx]
        noise = jax.random.normal(jax.random.PRNGKey(43), (n_augment, Nx)) * noise_level
        inputs_aug = inputs_aug.at[:, 2*Nx:3*Nx].add(noise)
        
        # Combine
        inputs = jnp.concatenate([inputs, inputs_aug])
        outputs = jnp.concatenate([outputs, outputs[aug_idx]])
    else:
        print("Moving with clean samples. No data augmentation")
    return inputs, outputs


# Prepare data for Network
# With 20% augmentation
input_net, output_net = prepare_network2_data(stress, velocity, excitation, time_grid, 
                                       augment_ratio=0, noise_level=0.005)

print("Network 2:")
print(f"Input shape: {input_net.shape}")   # (Ns*(Nt-1), 4*Nx + 4)
print(f"Output shape: {output_net.shape}") # (Ns*(Nt-1), Nx)

# on the training velocity array, before truncation-to-window is fine to inspect
tail_val = velocity[:, end_tidx-1, -1]      # surface velocity at last training timestep
rest_val = 0.5495
print("mean |tail - rest|:", np.mean(np.abs(tail_val - rest_val)))
print("max  |tail - rest|:", np.max(np.abs(tail_val - rest_val)))

#Free up memory
print("Freeing up some memory!")
del excitation, velocity, stress, time_grid

#Separate into train and test sets
Ntrain = int(0.8*input_net.shape[0])
perm = jax.random.permutation(jax.random.PRNGKey(0), input_net.shape[0])
train_idx = perm[:Ntrain]
test_idx = perm[Ntrain:]

input_net_train = input_net[train_idx]
input_net_test = input_net[test_idx]
output_net_train = output_net[train_idx]
output_net_test = output_net[test_idx]

#Free up some memory
del input_net, output_net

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

@jax.jit
def loss_fn(main_params, corr_params, branch_inputs, trunk_inputs, gt_outputs, dt=0.005):
    """
    Joint loss for Main DeepONet + FNO Correction.
    """
    
    # Extract fields
    stress_curr = branch_inputs[..., :Nx]
    stress_prev = branch_inputs[..., Nx:2*Nx]
    vel_curr = branch_inputs[..., 2*Nx:3*Nx]
    vel_prev = branch_inputs[..., 3*Nx:4*Nx]
    forcing_curr = branch_inputs[..., 4*Nx:4*Nx+1]
    forcing_prev = branch_inputs[..., 4*Nx+1:4*Nx+2]
    time_curr = branch_inputs[..., 4*Nx+2:4*Nx+3]
    time_prev = branch_inputs[..., 4*Nx+3:4*Nx+4]

    batch_size = branch_inputs.shape[0]

    # === MAIN NETWORK: RK4 → v̂(t+1) === #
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

    # === FNO CORRECTION: [v(t), v̂(t+1), z] → ε(t+1) === #
    z_grid = jnp.tile(spatial_grid[None, :], (batch_size, 1))
    fno_input = jnp.stack([vel_curr, v_pred, z_grid], axis=1)
    
    error_pred = corr_model_fn(corr_params, fno_input)
    error_pred = error_pred.squeeze(1)

    # === REFINED OUTPUT = TIDON output + FNO correction === #
    v_refined = v_pred + error_pred

    # === LOSS === #
    mse_loss = jnp.mean(jnp.square(v_refined - gt_outputs))
    l2_err = jnp.linalg.norm(v_refined - gt_outputs) / (jnp.linalg.norm(gt_outputs) + 1e-9)

    # At rest, the predicted rate must be zero
    rate_at_rest = main_model_fn(main_params, rest_branch_input, trunk_inputs)
    rest_loss = jnp.mean(jnp.square(rate_at_rest))

    total_loss = mse_loss + 3e-5 * rest_loss
    return total_loss, (l2_err, mse_loss, rest_loss)

@jax.jit
def update(main_params, corr_params, branch_inputs, trunk_inputs, gt_outputs,
           main_opt_state, corr_opt_state, key, noise_scale=1e-2):
    
    # Add noise to velocity(t)
    vel_noise = jax.random.normal(key, (branch_inputs.shape[0], Nx)) * noise_scale
    branch_inputs_noisy = branch_inputs.at[..., 2*Nx:3*Nx].add(vel_noise)

    (loss, (l2_err, mse_loss, rest_loss)), (main_grads, corr_grads) = jax.value_and_grad(
        loss_fn, argnums=(0, 1), has_aux=True
    )(main_params, corr_params, branch_inputs_noisy, trunk_inputs, gt_outputs)
    
    main_updates, main_opt_state = main_optimizer.update(main_grads, main_opt_state, main_params)
    corr_updates, corr_opt_state = corr_optimizer.update(corr_grads, corr_opt_state, corr_params)
    
    main_params = optax.apply_updates(main_params, main_updates)
    corr_params = optax.apply_updates(corr_params, corr_updates)
    
    return main_params, corr_params, main_opt_state, corr_opt_state, loss, l2_err, mse_loss, rest_loss


# Scaled value that PHYSICAL zero maps to, per field (min-max scaling)
_zv = (0.0 - scaling_params_vel['min'])    / (scaling_params_vel['max']    - scaling_params_vel['min']    + 1e-8)
_zs = (0.0 - scaling_params_stress['min']) / (scaling_params_stress['max'] - scaling_params_stress['min'] + 1e-8)
_ze = (0.0 - scaling_params_exc['min'])    / (scaling_params_exc['max']    - scaling_params_exc['min']    + 1e-8)
print(f"Rest-state scaled zeros -> vel:{_zv:.4f} stress:{_zs:.4f} exc:{_ze:.4f}")  # vel should be ~0.55

# Rest-state branch input (batch of 1): all fields at their scaled-zero, time at an in-window value
_t_rest = 0.0   # time is irrelevant here; nothing in the data is at rest at any time
rest_branch_input = jnp.concatenate([
    jnp.full((1, Nx), _zs),   # stress_t
    jnp.full((1, Nx), _zs),   # stress_tm1
    jnp.full((1, Nx), _zv),   # vel_t
    jnp.full((1, Nx), _zv),   # vel_tm1
    jnp.full((1, 1),  _ze),   # exc_t
    jnp.full((1, 1),  _ze),   # exc_tm1
    jnp.full((1, 1),  _t_rest),  # time_t
    jnp.full((1, 1),  _t_rest),  # time_tm1
], axis=-1)

#Form branch and trunk inputs train
grid = jnp.linspace(0, 1, Nx)[:, jnp.newaxis]  # (Nx, 1) - for DeepONet trunk

spatial_grid = grid[:, 0]  # (Nx,) - for FNO
branch_inputs_train = input_net_train
trunk_inputs_train = grid
outputs_train = output_net_train
print("TRAINING DATA")
print(f"Branch: {branch_inputs_train.shape}, Trunk: {trunk_inputs_train.shape}, "
      f"Output: {outputs_train.shape}")

#For branch and trunk inputs test
branch_inputs_test = input_net_test
trunk_inputs_test = grid
outputs_test = output_net_test
print("TESTING DATA")
print(f"Branch: {branch_inputs_test.shape}, Trunk: {trunk_inputs_test.shape}, " 
      f"Output: {outputs_test.shape}")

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

# Initialize model parameters
key1, key2 = jax.random.split(key)
main_params = model.init(key1, branch_inputs_train[0:1, ...], trunk_inputs_train[0:1, ...])

# Initialize FNO params
dummy_fno_input = jnp.zeros((1, 3, Nx))  # (batch, channels, spatial)
corr_params = corr_model.init(key2, dummy_fno_input)

# Count trainable parameters for both models
deeponet_params_count = sum(x.size for x in jax.tree_util.tree_leaves(main_params))
fno_params_count = sum(x.size for x in jax.tree_util.tree_leaves(corr_params))
total_params = deeponet_params_count + fno_params_count

print(f"TI-DeepONet trainable parameters: {deeponet_params_count:,}")
print(f"FNO correction network trainable parameters: {fno_params_count:,}")
print(f"Total trainable parameters: {total_params:,}")

# Optional: Print parameter shapes for each model
print("\nTI-DeepONet parameter shapes:")
print(jax.tree_util.tree_map(lambda x: x.shape, main_params))
print("\nFNO correction network parameter shapes:")
print(jax.tree_util.tree_map(lambda x: x.shape, corr_params))

# Optimizer setup
lr_scheduler = optax.exponential_decay(init_value=1e-3, transition_steps=5000, decay_rate=0.95)

main_optimizer = optax.adamw(learning_rate=lr_scheduler, weight_decay=1e-4)
corr_optimizer = optax.adamw(learning_rate=lr_scheduler, weight_decay=1e-4)

main_opt_state = main_optimizer.init(main_params)
corr_opt_state = corr_optimizer.init(corr_params)

training_loss_history = []
test_loss_history = []
num_epochs = args.epochs
batch_size = args.batch_size
noise_scale = args.noise_scale

min_test_loss = jnp.inf
min_test_l2_err = jnp.inf

filepath = args.output_dir
main_filename = "main_best_params.pkl"
corr_filename = "corr_best_params.pkl"

print("Starting training")
# for epoch in range(num_epochs):
for epoch in tqdm(range(num_epochs), desc="Training Progress"):   
    epoch_key = jax.random.PRNGKey(epoch)
    
    # Mini-batching
    shuffled_indices = jax.random.permutation(epoch_key, branch_inputs_train.shape[0])
    batch_indices = shuffled_indices[:batch_size]

    branch_inputs_train_batch = branch_inputs_train[batch_indices]
    outputs_train_batch = outputs_train[batch_indices]

    # Decay noise over training
    noise_scale_curr = args.noise_scale * max(0.2, 1 - epoch/(0.8 * num_epochs))

    if epoch == 0:
        print(f"Noise scale at start: {noise_scale_curr}")
    elif epoch == num_epochs - 1:
        print(f"Noise scale at end: {noise_scale_curr}")
    
    # Update both networks
    main_params, corr_params, main_opt_state, corr_opt_state, loss, _, mse_loss, rest_loss = update(
        main_params, corr_params,
        branch_inputs_train_batch, trunk_inputs_train, outputs_train_batch,
        main_opt_state, corr_opt_state,
        epoch_key, noise_scale_curr
    )

    training_loss_history.append(loss)
    
    # Test loss
    test_loss, (test_l2_err, _, _ )= loss_fn(
        main_params, corr_params,
        branch_inputs_test, trunk_inputs_test, outputs_test
    )
    test_loss_history.append(test_loss)
    
    # Save best model
    if test_loss < min_test_loss:
        best_main_params = main_params
        best_corr_params = corr_params
        save_model_params(best_main_params, path=filepath, filename=main_filename)
        save_model_params(best_corr_params, path=filepath, filename=corr_filename)
        min_test_loss = test_loss
    
    if test_l2_err < min_test_l2_err:
        min_test_l2_err = test_l2_err
    
    # Print progress
    if epoch % 500 == 0:
        print(f"Epoch: {epoch}, train_loss: {loss:.6e}, "
              f"mse_loss: {mse_loss:.6e}, rest_loss: {rest_loss:6e}, "
              f"test_loss: {test_loss:.6e}, "
              f"best_test_loss: {min_test_loss:.6e}, "
              f"best_test_l2_err: {min_test_l2_err:.6e}")

print("Training complete. Proceeding to saving loss curves!")

plt.figure(dpi = 130)
plt.semilogy(np.arange(len(training_loss_history)), training_loss_history, label = "Train loss")
plt.semilogy(np.arange(len(test_loss_history)), test_loss_history, label = "Test loss")

plt.xlabel("Epochs")
plt.ylabel("Loss")

plt.tick_params(which = 'major', axis = 'both', direction = 'in', length = 6)
plt.tick_params(which = 'minor', axis = 'both', direction = 'in', length = 3.5)
plt.minorticks_on()

plt.grid(alpha = 0.3)
plt.legend(loc = 'best')

save = True
if save:
    plt.savefig(filepath + f"/loss_plot.pdf", dpi = 300)
plt.show()
print("Program executed successfully!")