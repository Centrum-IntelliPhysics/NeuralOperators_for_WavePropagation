#Import the necessary standard set of libraries

#JAX essentials
import matplotlib.pyplot as plt
import jax, jaxlib
import jax.numpy as jnp
import flax
from flax import linen as nn
import optax
import os, sys
import pickle
import numpy as np

def set_plot_style():
    plt.rcParams['font.family'] = 'DeJavu Serif'
    plt.rcParams['font.serif'] = ['Times New Roman']

def save_model_params(params, path, filename):
    
    #Create output directory for saving model params
    if not os.path.exists(path):
        os.makedirs(path)
    
    save_path = os.path.join(path, filename)
    with open(save_path, 'wb') as f:
        pickle.dump(params, f)

def load_model_params(path, filename):
    load_path = os.path.join(path, filename)
    with open(load_path, 'rb') as f:
        params = pickle.load(f)
    return params

def dataloader(key, dataset_x, dataset_y, batch_size, one_batch=True):
    n_samples = dataset_x.shape[0]
    n_batches = int(jnp.ceil(n_samples / batch_size))
    
    key, subkey = jax.random.split(key)  # Split the key
    permutation = jax.random.permutation(key, n_samples)
    
    if one_batch:  
        batch_id = int(jax.random.randint(subkey, (), 0, n_batches))  # Use subkey
        start = batch_id * batch_size
        end = min((batch_id + 1) * batch_size, n_samples)
        batch_indices = permutation[start:end]
        yield dataset_x[batch_indices], dataset_y[batch_indices]
    else:
        for batch_id in range(n_batches):
            start = batch_id * batch_size
            end = min((batch_id + 1) * batch_size, n_samples)
            batch_indices = permutation[start:end]
            yield dataset_x[batch_indices], dataset_y[batch_indices]

#Normalize inputs
def normalize_inputs(X, eps=1e-8, scaling="min_max"):
    
    Ns, m = X.shape
    scaling_params = {"min": None, "max": None, "mean": None, "std_dev": None}
    if scaling == "min_max":
        X_min = np.min(X)
        X_max = np.max(X)
        X_scaled = (X - X_min)/(X_max - X_min + eps)
        scaling_params['min'], scaling_params['max'] = X_min, X_max
    elif scaling == "standard":
        X_mean = np.mean(X, axis=0)
        X_std = np.std(X, axis=0)
        X_scaled = (X - X_mean)/(X_std + eps)
        scaling_params['mean'], scaling_params['std'] = X_mean, X_std
    else:
        pass
    return X_scaled, scaling_params

#Normalize outputs
def normalize_outputs(X, eps=1e-8, scaling="min_max"):
    
    Ns, Nt, Nx = X.shape
    X_reshaped = X.reshape(Ns, Nt*Nx)
    scaling_params = {"min": None, "max": None, "mean": None, "std_dev": None}
    if scaling == "min_max":        
        X_min = np.min(X_reshaped)
        X_max = np.max(X_reshaped)
        X_scaled_reshaped = (X_reshaped - X_min)/(X_max - X_min + eps)
        X_scaled = X_scaled_reshaped.reshape(Ns, Nt, Nx)
        scaling_params['min'], scaling_params['max'] = X_min, X_max
    elif scaling == "standard":
        X_mean = np.mean(X_reshaped, axis=0)
        X_std = np.std(X_reshaped, axis=0)
        X_scaled_reshaped = (X_reshaped - X_mean)/(X_std + eps)
        X_scaled = X_scaled_reshaped.reshape(Ns, Nt, Nx)
        scaling_params['mean'], scaling_params['std'] = X_mean, X_std
    else:
        pass
    return X_scaled, scaling_params