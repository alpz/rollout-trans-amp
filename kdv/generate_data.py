"""
KdV data generation
===================
Generates trajectories of the 1D Korteweg–de Vries equation

    u_t + u u_x + u_xxx = 0

on a periodic domain via a pseudospectral method (FFT in space, RK45 in time)
and saves them as a single ``.npz`` file with train / val / test splits.

Usage
-----
    python generate_data.py --save_dir ./data
    python generate_data.py --save_dir ./data --n_samples 800 --n_timesteps 200 \
                            --t_max 100 --ic_type soliton

The output file ``<save_dir>/kdv_dataset.npz`` contains the keys
``train``, ``val``, ``test``, ``x``, ``t``.  The training script
(``train.py``) loads this file directly.
"""

import argparse
import os

import numpy as np
from scipy.fft import fft, ifft, fftfreq
from scipy.integrate import solve_ivp


class KdVDataGenerator:
    def __init__(self, x_min=-20.0, x_max=20.0, nx=256):
        self.x_min, self.x_max, self.nx = x_min, x_max, nx
        self.x  = np.linspace(x_min, x_max, nx, endpoint=False)
        self.dx = self.x[1] - self.x[0]
        self.k  = 2 * np.pi * fftfreq(nx, self.dx)
        self.k3 = (1j * self.k) ** 3

    def _rhs(self, t, u):
        u_hat = fft(u)
        u_x   = np.real(ifft(1j * self.k * u_hat))
        u_xxx = np.real(ifft(self.k3 * u_hat))
        return -u * u_x - u_xxx

    def initial_condition(self, ic_type, rng):
        if ic_type == 'soliton':
            amp   = rng.uniform(0.5, 2.0)
            pos   = rng.uniform(self.x_min + 5, self.x_max - 5)
            width = rng.uniform(0.5, 2.0)
            return amp * (1.0 / np.cosh((self.x - pos) / width)) ** 2
        if ic_type == 'gaussian':
            amp   = rng.uniform(0.5, 2.0)
            pos   = rng.uniform(self.x_min + 5, self.x_max - 5)
            width = rng.uniform(1.0, 3.0)
            return amp * np.exp(-((self.x - pos) / width) ** 2)
        if ic_type == 'mixed':
            u0 = np.zeros_like(self.x)
            for _ in range(rng.integers(1, 4)):
                amp   = rng.uniform(0.3, 1.5)
                pos   = rng.uniform(self.x_min + 2, self.x_max - 2)
                width = rng.uniform(0.5, 2.0)
                u0 += amp * (1.0 / np.cosh((self.x - pos) / width)) ** 2
            return u0
        raise ValueError(f"Unknown ic_type: {ic_type}")

    def simulate(self, u0, t_eval, rtol=1e-6):
        sol = solve_ivp(self._rhs, (t_eval[0], t_eval[-1]), u0,
                        method='RK45', t_eval=t_eval, rtol=rtol)
        return sol.y.T  # (n_timesteps, nx)


def generate_dataset(n_train, n_val, n_test, n_timesteps, t_max, ic_type,
                     nx, x_min, x_max, seed):
    rng = np.random.default_rng(seed)
    gen = KdVDataGenerator(x_min=x_min, x_max=x_max, nx=nx)
    t_eval = np.linspace(0.0, t_max, n_timesteps)

    n_samples = n_train + n_val + n_test
    trajs = np.empty((n_samples, n_timesteps, nx), dtype=np.float32)
    for i in range(n_samples):
        u0 = gen.initial_condition(ic_type, rng)
        trajs[i] = gen.simulate(u0, t_eval).astype(np.float32)
        print(f"  trajectory {i + 1}/{n_samples}")

    perm = rng.permutation(n_samples)
    train_idx = perm[:n_train]
    val_idx   = perm[n_train : n_train + n_val]
    test_idx  = perm[n_train + n_val :]

    return {
        'train': trajs[train_idx],
        'val':   trajs[val_idx],
        'test':  trajs[test_idx],
        'x':     gen.x,
        't':     t_eval,
    }


def main():
    p = argparse.ArgumentParser(description="Generate KdV dataset")
    p.add_argument('--save_dir',    type=str,   default='./data')
    p.add_argument('--n_train',     type=int,   default=256)
    p.add_argument('--n_val',       type=int,   default=64)
    p.add_argument('--n_test',      type=int,   default=64)
    p.add_argument('--n_timesteps', type=int,   default=200)
    p.add_argument('--t_max',       type=float, default=100.0)
    p.add_argument('--nx',          type=int,   default=256)
    p.add_argument('--x_min',       type=float, default=-20.0)
    p.add_argument('--x_max',       type=float, default=20.0)
    p.add_argument('--ic_type',     type=str,   default='soliton',
                   choices=['soliton', 'gaussian', 'mixed'])
    p.add_argument('--seed',        type=int,   default=42)
    args = p.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    out_path = os.path.join(args.save_dir, 'kdv_dataset.npz')

    n_total = args.n_train + args.n_val + args.n_test
    print(f"Generating {n_total} KdV trajectories "
          f"(train={args.n_train}, val={args.n_val}, test={args.n_test}; "
          f"N={args.nx}, T={args.n_timesteps}, t_max={args.t_max})")
    ds = generate_dataset(args.n_train, args.n_val, args.n_test,
                          args.n_timesteps, args.t_max, args.ic_type,
                          args.nx, args.x_min, args.x_max, args.seed)
    np.savez(out_path, **ds)
    print(f"Saved → {out_path}")
    print(f"  train: {ds['train'].shape}  val: {ds['val'].shape}  "
          f"test: {ds['test'].shape}")


if __name__ == "__main__":
    main()
