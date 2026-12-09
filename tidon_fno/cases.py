"""Settings for the four cases reported in the paper.

Each case fixes the FNO mode count, the training window, the evaluation
window and the training noise scale. Everything else is shared and listed
in COMMON.

end_tidx  : number of time levels in the training interval [0, T_tr).
            With dt = 0.005 s, T_tr = end_tidx * dt.
t_eval    : end of the evaluation window [0, T] in seconds.
depth     : total depth of the soil column in metres (used for plotting).
"""

COMMON = {
    "seed": 42,
    "batch_size": 64,
    "epochs": 300000,
    "latent_size": 100,
    "hidden_width": 128,
    "hidden_layers": 5,
    "fno_width": 64,
    "fno_blocks": 4,
    "lr_init": 1e-3,
    "lr_transition_steps": 5000,
    "lr_decay_rate": 0.95,
    "weight_decay": 1e-4,
}

CASES = {
    "deep_0.5hz": {
        "depth": 280.0,
        "fno_modes": 24,
        "end_tidx": 800,      # T_tr = 4 s
        "t_eval": 8.0,
        "noise_scale": 0.0035,
    },
    "deep_3.5hz": {
        "depth": 280.0,
        "fno_modes": 32,
        "end_tidx": 400,      # T_tr = 2 s
        "t_eval": 4.0,
        "noise_scale": 0.0035,
    },
    "shallow_3.5hz": {
        "depth": 50.0,
        "fno_modes": 32,
        "end_tidx": 200,      # T_tr = 1 s
        "t_eval": 2.0,
        "noise_scale": 0.003,
    },
    "shallow_6hz": {
        "depth": 50.0,
        "fno_modes": 32,
        "end_tidx": 100,      # T_tr = 0.5 s
        "t_eval": 1.5,
        "noise_scale": 0.0035,
    },
}


def get_case(name):
    if name not in CASES:
        raise ValueError(f"Unknown case '{name}'. Choose from: {', '.join(CASES)}")
    cfg = dict(COMMON)
    cfg.update(CASES[name])
    cfg["name"] = name
    return cfg
