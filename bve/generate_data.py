"""
2D Barotropic Vorticity Equation: data generator
==================================================
Solves the 2D BVE on a doubly-periodic domain with a pseudospectral method
(2/3 dealiasing) and RK4 time stepping, then saves an HDF5 dataset.

    dζ/dt + J(ψ, ζ + βy) = ν(-∇²)^p ζ - rζ

Usage
-----
    python generate_data.py --output ./data/bve_dataset.h5
    python generate_data.py --output ./data/bve_dataset.h5 --N 64 --n_traj 1000
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
from tqdm import tqdm


def make_wavenumbers(N, L):
    k = np.fft.rfftfreq(N, d=L / (2 * np.pi * N))
    l = np.fft.fftfreq(N,  d=L / (2 * np.pi * N))
    KX, KY = np.meshgrid(k, l, indexing='xy')
    K2 = KX ** 2 + KY ** 2
    K2[0, 0] = 1.0
    return KX, KY, K2


def dealias_mask(N):
    kmax = N // 3
    k = np.fft.rfftfreq(N, d=1.0 / N).astype(int)
    l = np.fft.fftfreq(N,  d=1.0 / N).astype(int)
    KX, KY = np.meshgrid(k, l, indexing='xy')
    return (np.abs(KX) < kmax) & (np.abs(KY) < kmax)


def invert_laplacian(zeta_hat, K2):
    psi_hat = -zeta_hat / K2
    psi_hat[0, 0] = 0.0
    return psi_hat


def jacobian_hat(psi_hat, q_hat, KX, KY, N):
    dpsi_dx = np.fft.irfft2(1j * KX * psi_hat, s=(N, N))
    dpsi_dy = np.fft.irfft2(1j * KY * psi_hat, s=(N, N))
    dq_dx   = np.fft.irfft2(1j * KX * q_hat,   s=(N, N))
    dq_dy   = np.fft.irfft2(1j * KY * q_hat,   s=(N, N))
    return np.fft.rfft2(dpsi_dx * dq_dy - dpsi_dy * dq_dx)


def bve_rhs(zeta_hat, KX, KY, K2, mask, beta, nu, nu_order, r):
    N = KX.shape[0]
    psi_hat       = invert_laplacian(zeta_hat, K2)
    beta_term_hat = 1j * KX * psi_hat * beta
    jac_hat       = jacobian_hat(psi_hat, zeta_hat, KX, KY, N)
    visc_hat      = -nu * (K2 ** nu_order) * zeta_hat
    drag_hat      = -r * zeta_hat
    rhs = -(jac_hat + beta_term_hat) + visc_hat + drag_hat
    rhs[0, 0] = 0.0
    return rhs * mask


def rk4_step(zeta_hat, dt, KX, KY, K2, mask, beta, nu, nu_order, r):
    f = lambda z: bve_rhs(z, KX, KY, K2, mask, beta, nu, nu_order, r)
    k1 = f(zeta_hat)
    k2 = f(zeta_hat + 0.5 * dt * k1)
    k3 = f(zeta_hat + 0.5 * dt * k2)
    k4 = f(zeta_hat + dt * k3)
    return (zeta_hat + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)) * mask


def random_ic(N, K2, mask, rng, k_peak, amplitude):
    """Gaussian random vorticity field with E(k) ∝ k^4 exp(-2(k/k_peak)²)."""
    k_mag = np.sqrt(K2)
    k_mag[0, 0] = 1.0
    spectrum = k_mag ** 4 * np.exp(-2 * (k_mag / k_peak) ** 2)
    spectrum[0, 0] = 0.0
    phase = rng.uniform(0, 2 * np.pi, size=spectrum.shape)
    zeta_hat = np.sqrt(spectrum) * np.exp(1j * phase) * mask
    zeta = np.fft.irfft2(zeta_hat, s=(N, N))
    zeta_hat = np.fft.rfft2(zeta / (zeta.std() + 1e-12) * amplitude)
    return zeta_hat * mask


def generate_dataset(output_path, N, L, beta, nu, nu_order, r,
                     dt, T_spinup, T_record, save_every,
                     n_traj, k_peak, ic_amplitude, seed):
    rng = np.random.default_rng(seed)
    KX, KY, K2 = make_wavenumbers(N, L)
    mask = dealias_mask(N)

    n_spinup = int(T_spinup / dt)
    n_record = int(T_record / dt)
    n_saves  = n_record // save_every
    dt_out   = dt * save_every

    print(f"grid: {N}x{N}  dt={dt}  dt_out={dt_out:.4f}")
    print(f"spinup steps={n_spinup}  record steps={n_record}  "
          f"snapshots/traj={n_saves}  trajectories={n_traj}")
    print(f"output: {output_path}")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(output_path, 'w') as f:
        meta = f.create_group('metadata')
        meta.attrs.update(dict(
            N=N, L=L, beta=beta, nu=nu, nu_order=nu_order, r=r,
            dt=dt, dt_out=dt_out, T_spinup=T_spinup, T_record=T_record,
            save_every=save_every, n_traj=n_traj, k_peak=k_peak, seed=seed,
            description='2D barotropic vorticity equation, pseudo-spectral RK4',
        ))

        x = np.linspace(0, L, N, endpoint=False)
        f.create_dataset('x', data=x)
        f.create_dataset('y', data=x)
        f.create_dataset('t', data=np.arange(n_saves) * dt_out)

        dset = f.create_dataset(
            'vorticity',
            shape=(n_traj, n_saves, N, N), dtype=np.float32,
            chunks=(1, 1, N, N),
            compression='gzip', compression_opts=4,
        )

        for traj in tqdm(range(n_traj), desc='trajectories'):
            zeta_hat = random_ic(N, K2, mask, rng, k_peak, ic_amplitude)
            for _ in range(n_spinup):
                zeta_hat = rk4_step(zeta_hat, dt, KX, KY, K2, mask,
                                    beta, nu, nu_order, r)
            snap = 0
            for step in range(n_record):
                if step % save_every == 0:
                    dset[traj, snap] = np.fft.irfft2(
                        zeta_hat, s=(N, N)).astype(np.float32)
                    snap += 1
                zeta_hat = rk4_step(zeta_hat, dt, KX, KY, K2, mask,
                                    beta, nu, nu_order, r)

        write_split(f, n_traj, val_split=0.10, test_split=0.10, seed=seed)

    print(f"saved {output_path}")
    print(f"vorticity shape: ({n_traj}, {n_saves}, {N}, {N})")


def write_split(h5_handle, n_traj, val_split, test_split, seed):
    """Write a fixed train/val/test trajectory-index split into the file."""
    rng = np.random.default_rng(seed + 1)
    idx = rng.permutation(n_traj)
    n_test  = max(1, int(n_traj * test_split))
    n_val   = max(1, int(n_traj * val_split))
    test_idx, val_idx, train_idx = (idx[:n_test],
                                    idx[n_test:n_test + n_val],
                                    idx[n_test + n_val:])
    if 'split' in h5_handle:
        del h5_handle['split']
    g = h5_handle.create_group('split')
    g.create_dataset('train', data=train_idx)
    g.create_dataset('val',   data=val_idx)
    g.create_dataset('test',  data=test_idx)
    print(f"split: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output',       type=str,   default='./data/bve_dataset.h5')
    p.add_argument('--N',            type=int,   default=64)
    p.add_argument('--L',            type=float, default=2 * np.pi)
    p.add_argument('--beta',         type=float, default=1.0)
    p.add_argument('--nu',           type=float, default=1e-8)
    p.add_argument('--nu_order',     type=int,   default=2)
    p.add_argument('--r',            type=float, default=0.01)
    p.add_argument('--dt',           type=float, default=5e-4)
    p.add_argument('--T_spinup',     type=float, default=2.0)
    p.add_argument('--T_record',     type=float, default=10.0)
    p.add_argument('--save_every',   type=int,   default=100)
    p.add_argument('--n_traj',       type=int,   default=1000)
    p.add_argument('--k_peak',       type=int,   default=6)
    p.add_argument('--ic_amplitude', type=float, default=1.5)
    p.add_argument('--seed',         type=int,   default=42)
    args = p.parse_args()

    generate_dataset(
        output_path=args.output,
        N=args.N, L=args.L, beta=args.beta, nu=args.nu,
        nu_order=args.nu_order, r=args.r, dt=args.dt,
        T_spinup=args.T_spinup, T_record=args.T_record,
        save_every=args.save_every, n_traj=args.n_traj,
        k_peak=args.k_peak, ic_amplitude=args.ic_amplitude,
        seed=args.seed,
    )


if __name__ == '__main__':
    main()
