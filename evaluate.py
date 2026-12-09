#!/usr/bin/env python
"""Peak-normalized RMSE (NRMSE) of a rollout, as reported in Table 3 of the paper.

Example:
    python evaluate.py --case shallow_3.5hz \
        --predictions results/shallow_3.5hz/predictions.npz

For each profile k, with A(k) the peak absolute reference velocity over the
evaluation window [0, T] (all depths and time levels):

    full-window NRMSE    = RMS of the error over [0, T]      / A(k)
    extrapolation NRMSE  = RMS of the error over [T_tr, T]   / A(k)

Errors are computed in physical units. The first two time levels, which are
taken from the reference, are included in the full-window average.
"""

import argparse
import csv
import os

import numpy as np

from tidon_fno.cases import get_case
from tidon_fno.data import to_physical


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True,
                        choices=["deep_0.5hz", "deep_3.5hz", "shallow_3.5hz", "shallow_6hz"])
    parser.add_argument("--predictions", required=True, help=".npz file written by inference.py")
    parser.add_argument("--end_tidx", type=int, default=None,
                        help="first time level outside the training interval (default: the case's value)")
    parser.add_argument("--t_eval", type=float, default=None,
                        help="end of the evaluation window in seconds (default: the case's value)")
    parser.add_argument("--csv", default=None, help="optional path for per-profile errors")
    args = parser.parse_args()

    cfg = get_case(args.case)
    n_tr = cfg["end_tidx"] if args.end_tidx is None else args.end_tidx
    t_eval = cfg["t_eval"] if args.t_eval is None else args.t_eval

    rec = np.load(args.predictions, allow_pickle=True)
    sp = rec["scaling_params_vel"].item()
    tspan = np.asarray(rec["tspan"], dtype=np.float64).reshape(-1)
    dt = tspan[1] - tspan[0]

    n_eval = min(int(round(t_eval / dt)) + 1, tspan.size)
    pred = to_physical(np.asarray(rec["pred_vel_all"], dtype=np.float64)[:, :n_eval, :], sp)
    ref = to_physical(np.asarray(rec["velocity"], dtype=np.float64)[:, :n_eval, :], sp)
    Ns = ref.shape[0]

    if not 2 <= n_tr < n_eval:
        raise ValueError(f"end_tidx = {n_tr} must lie inside the evaluation window of {n_eval} levels")

    peak = np.max(np.abs(ref.reshape(Ns, -1)), axis=1)
    err = pred - ref
    nrmse_full = np.sqrt(np.mean(err.reshape(Ns, -1) ** 2, axis=1)) / peak
    nrmse_ex = np.sqrt(np.mean(err[:, n_tr:, :].reshape(Ns, -1) ** 2, axis=1)) / peak

    order = np.argsort(nrmse_full)
    i_low = int(order[0])
    i_med = int(np.argmin(np.abs(nrmse_full - np.median(nrmse_full))))
    i_high = int(order[-1])

    print(f"case                 : {args.case}")
    print(f"profiles             : {Ns}")
    print(f"evaluation window    : [0, {tspan[n_eval - 1]:.3f}] s, {n_eval} time levels")
    print(f"extrapolation        : [{tspan[n_tr]:.3f}, {tspan[n_eval - 1]:.3f}] s, {n_eval - n_tr} time levels")
    print(f"full-window NRMSE    : mean {100 * nrmse_full.mean():.2f}%, median {100 * np.median(nrmse_full):.2f}%")
    print(f"extrapolation NRMSE  : mean {100 * nrmse_ex.mean():.2f}%, median {100 * np.median(nrmse_ex):.2f}%")
    print("selected profiles (ranked by full-window NRMSE):")
    for label, i in (("lowest", i_low), ("near-median", i_med), ("highest", i_high)):
        print(f"  {label:<12s} profile {i:4d}  {100 * nrmse_full[i]:.2f}%")

    if args.csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["profile", "nrmse_full_percent", "nrmse_extrapolation_percent"])
            for k in range(Ns):
                w.writerow([k, f"{100 * nrmse_full[k]:.6f}", f"{100 * nrmse_ex[k]:.6f}"])
        print(f"per-profile errors written to {args.csv}")


if __name__ == "__main__":
    main()
