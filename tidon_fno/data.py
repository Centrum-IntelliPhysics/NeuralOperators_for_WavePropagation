"""Loading and scaling of the soil-column datasets.

Each case folder holds five arrays produced by the numerical solver:

    velocity_arr.npy         (Ns, Nt, Nx)  particle velocity
    stress_arr.npy           (Ns, Nt, Nx)  shear stress
    Vs_profile_arr.npy       (Ns, Nx)      shear-wave velocity profile
    base_excitation_arr.npy  (Ns, Nt)      incident base motion (DOG3 wavelet)
    time_arr.npy             (1, Nt)       time grid in seconds

The forcing supplied to the network is the base traction
f(t) = 2 * rho * c_s * u_b(t), with rho = 2000 kg/m^3 and c_s the largest
shear-wave velocity of the profile. All three fields are min-max scaled with
a single global minimum and maximum per field.
"""

import os

import jax.numpy as jnp
import numpy as np

from .utils_jax import normalize_inputs, normalize_outputs

RHO = 2000


def load_dataset(data_dir):
    """Load a case folder and return the scaled fields and scaling parameters."""
    velocity = jnp.load(os.path.join(data_dir, "velocity_arr.npy"))
    stress = jnp.load(os.path.join(data_dir, "stress_arr.npy"))
    Vs_profile_arr = jnp.load(os.path.join(data_dir, "Vs_profile_arr.npy"))
    base_excitation = jnp.load(os.path.join(data_dir, "base_excitation_arr.npy"))
    tspan = jnp.load(os.path.join(data_dir, "time_arr.npy"))[0]

    # Time-dependent base traction per profile
    excitation_lst = []
    for k in range(base_excitation.shape[0]):
        Cs = np.max(Vs_profile_arr[k, :])
        excitation_lst.append(2 * RHO * Cs * base_excitation[k, :])
    excitation = jnp.array(excitation_lst)

    excitation, scaling_params_exc = normalize_inputs(excitation, scaling="min_max")
    velocity, scaling_params_vel = normalize_outputs(velocity, scaling="min_max")
    stress, scaling_params_stress = normalize_outputs(stress, scaling="min_max")

    return {
        "velocity": velocity,
        "stress": stress,
        "excitation": excitation,
        "tspan": tspan,
        "scaling_params_vel": scaling_params_vel,
        "scaling_params_stress": scaling_params_stress,
        "scaling_params_exc": scaling_params_exc,
    }


def to_physical(field_scaled, scaling_params, eps=1e-8):
    """Invert the min-max scaling applied in utils_jax.normalize_outputs."""
    vmin = float(scaling_params["min"])
    vmax = float(scaling_params["max"])
    return field_scaled * (vmax - vmin + eps) + vmin
