"""
KdV U-FNO baseline: training and evaluation
============================================
1D U-FNO autoregressive rollout model for the Korteweg–de Vries equation,
trained either as a baseline or with the latent-Jacobian commutativity
regularization.

Architecture (after lift to ``width`` channels):
    [FNOBlock]   × n_fno_layers     plain spectral mixing
    [UFNOBlock]  × n_ufno_layers    spectral + small UNet path
    [project]                       width → output_channels

The encode/decode/F interface mirrors the UNet baseline (`train.py`) and the
plain FNO baseline (`fno_train.py`) so the JVP regularizer drops in unchanged.

Training
--------
    python ufno_train.py --train --variant baseline      \\
                         --data_path ./data/kdv_dataset.npz
    python ufno_train.py --train --variant commutativity \\
                         --data_path ./data/kdv_dataset.npz

Evaluation only
---------------
    python ufno_train.py --eval_only --data_path ./data/kdv_dataset.npz \\
        --ckpt_paths baseline:./checkpoints/0/baseline/best.pth \\
                     commutativity:./checkpoints/1/commutativity/best.pth
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import jvp, vjp
from torch.utils.data import DataLoader, Dataset
from tqdm import trange

from utils import setup_logger, create_run_dirs, save_checkpoint, load_checkpoint


SEED = 15
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ===========================================================================
# Dataset
# ===========================================================================

class PDEDataset(Dataset):
    def __init__(self, traj: np.ndarray):
        self.x = traj[:, :-1]
        self.y = traj[:,  1:]
        self.x = self.x.reshape(-1, self.x.shape[-1])
        self.y = self.y.reshape(-1, self.y.shape[-1])
        self.x = torch.tensor(self.x, dtype=torch.float32).unsqueeze(1)
        self.y = torch.tensor(self.y, dtype=torch.float32).unsqueeze(1).unsqueeze(1)

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        new_idx = np.random.randint(0, self.x.shape[0])
        return self.x[idx], self.y[idx], self.x[new_idx], self.y[new_idx]


# ===========================================================================
# U-FNO architecture
# ===========================================================================

@dataclass
class UFNOConfig:
    spatial_size:     int = 256
    modes:            int = 64
    width:            int = 128
    n_fno_layers:     int = 2
    n_ufno_layers:    int = 4
    unet_depth:       int = 2
    unet_kernel_size: int = 3
    input_channels:   int = 1
    output_channels:  int = 1
    activation:       str = 'gelu'
    dropout:          float = 0.0
    n_encoder_layers: Optional[int] = None

    def __post_init__(self):
        n_total = self.n_fno_layers + self.n_ufno_layers
        if self.n_encoder_layers is None:
            self.n_encoder_layers = n_total // 2
        assert n_total >= 2
        assert 0 < self.n_encoder_layers < n_total
        assert self.modes <= self.spatial_size // 2 + 1
        assert self.spatial_size % (2 ** self.unet_depth) == 0

    @property
    def n_total_layers(self) -> int:
        return self.n_fno_layers + self.n_ufno_layers


def _make_act(activation):
    return {'relu': nn.ReLU, 'gelu': nn.GELU, 'silu': nn.SiLU}[activation]()


class SpectralConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, modes):
        super().__init__()
        self.in_channels  = in_channels
        self.out_channels = out_channels
        self.modes        = modes
        scale = 1.0 / (in_channels * out_channels)
        self.weights = nn.Parameter(scale * torch.rand(in_channels, out_channels, modes, 2))

    @staticmethod
    def _complex_mul(x_real, x_imag, w_real, w_imag):
        out_real = (torch.einsum('bim,iom->bom', x_real, w_real)
                    - torch.einsum('bim,iom->bom', x_imag, w_imag))
        out_imag = (torch.einsum('bim,iom->bom', x_real, w_imag)
                    + torch.einsum('bim,iom->bom', x_imag, w_real))
        return out_real, out_imag

    def forward(self, x):
        B, _, N = x.shape
        x_ft = torch.fft.rfft(x, dim=-1, norm='ortho')
        n_freq = N // 2 + 1
        m = min(self.modes, n_freq)
        x_real = x_ft.real[:, :, :m]
        x_imag = x_ft.imag[:, :, :m]
        w_real = self.weights[:, :, :m, 0]
        w_imag = self.weights[:, :, :m, 1]
        out_real, out_imag = self._complex_mul(x_real, x_imag, w_real, w_imag)
        out_ft = torch.zeros(B, self.out_channels, n_freq,
                             dtype=torch.complex64, device=x.device)
        out_ft[:, :, :m] = torch.complex(out_real, out_imag)
        return torch.fft.irfft(out_ft, n=N, dim=-1, norm='ortho')


class UNetPath1d(nn.Module):
    """Compact 1D UNet inserted into each U-FNO block."""
    def __init__(self, channels, depth=2, kernel_size=3, activation='gelu'):
        super().__init__()
        ks  = kernel_size
        pad = ks // 2
        self.depth = depth
        self.enc_convs = nn.ModuleList([
            nn.Conv1d(channels, channels, ks, padding=pad, padding_mode='circular')
            for _ in range(depth)
        ])
        self.downs = nn.ModuleList([
            nn.Conv1d(channels, channels, 2, stride=2) for _ in range(depth)
        ])
        self.bot = nn.Conv1d(channels, channels, ks, padding=pad, padding_mode='circular')
        self.ups = nn.ModuleList([
            nn.ConvTranspose1d(channels, channels, 2, stride=2) for _ in range(depth)
        ])
        self.dec_convs = nn.ModuleList([
            nn.Conv1d(channels * 2, channels, ks, padding=pad, padding_mode='circular')
            for _ in range(depth)
        ])
        self.act = _make_act(activation)

    def forward(self, x):
        skips: List[torch.Tensor] = []
        for ec, dn in zip(self.enc_convs, self.downs):
            x = self.act(ec(x))
            skips.append(x)
            x = dn(x)
        x = self.act(self.bot(x))
        for up, dc, skip in zip(self.ups, self.dec_convs, reversed(skips)):
            x = up(x)
            x = torch.cat([x, skip], dim=1)
            x = self.act(dc(x))
        return x


class FNOBlock(nn.Module):
    def __init__(self, width, modes, activation='gelu', last=False):
        super().__init__()
        self.spec  = SpectralConv1d(width, width, modes)
        self.local = nn.Conv1d(width, width, kernel_size=1)
        self.act   = _make_act(activation)
        self.last  = last

    def forward(self, x):
        y = self.spec(x) + self.local(x)
        if not self.last:
            y = self.act(y)
        return y


class UFNOBlock(nn.Module):
    """Spectral path + small UNet path + 1x1 conv path, summed."""
    def __init__(self, width, modes, unet_depth=2, unet_kernel_size=3,
                 activation='gelu', last=False):
        super().__init__()
        self.spec  = SpectralConv1d(width, width, modes)
        self.unet  = UNetPath1d(width, depth=unet_depth,
                                kernel_size=unet_kernel_size, activation=activation)
        self.local = nn.Conv1d(width, width, kernel_size=1)
        self.act   = _make_act(activation)
        self.last  = last

    def forward(self, x):
        y = self.spec(x) + self.unet(x) + self.local(x)
        if not self.last:
            y = self.act(y)
        return y


class UFNODynamics(nn.Module):
    """1D U-FNO. Same encode/decode/F interface as UNet/FNO baselines."""

    def __init__(self, cfg: UFNOConfig):
        super().__init__()
        self.cfg = cfg
        self.lift = nn.Linear(cfg.input_channels, cfg.width)

        n_total = cfg.n_total_layers
        blocks: List[nn.Module] = []
        for i in range(cfg.n_fno_layers):
            last = (i == n_total - 1)
            blocks.append(FNOBlock(cfg.width, cfg.modes, cfg.activation, last=last))
        for j in range(cfg.n_ufno_layers):
            i = cfg.n_fno_layers + j
            last = (i == n_total - 1)
            blocks.append(UFNOBlock(cfg.width, cfg.modes,
                                    unet_depth=cfg.unet_depth,
                                    unet_kernel_size=cfg.unet_kernel_size,
                                    activation=cfg.activation, last=last))
        self.blocks = nn.ModuleList(blocks)
        self.drop = nn.Dropout(cfg.dropout) if cfg.dropout > 0 else nn.Identity()
        self.project = nn.Sequential(
            nn.Linear(cfg.width, cfg.width),
            _make_act(cfg.activation),
            nn.Linear(cfg.width, cfg.output_channels),
        )

    def encode(self, x):
        x = x.transpose(1, 2)
        x = self.lift(x)
        x = x.transpose(1, 2)
        for i in range(self.cfg.n_encoder_layers):
            x = self.blocks[i](x)
        x = self.drop(x)
        return x, []

    def decode(self, z, skip_last):
        x = z
        for i in range(self.cfg.n_encoder_layers, self.cfg.n_total_layers):
            x = self.blocks[i](x)
        x = x.transpose(1, 2)
        x = self.project(x)
        x = x.transpose(1, 2)
        return x

    def F(self, z, skip_last):
        return self.encode(self.decode(z, skip_last))

    def forward(self, x):
        z, skip = self.encode(x)
        return self.decode(z, skip), z


# ===========================================================================
# JVP-based commutativity regularizer (identical to train.py / fno_train.py)
# ===========================================================================

def latent_jvp(model, bottleneck, skip_connections, v_bottleneck, v_skips, norm=False):
    batch_size = bottleneck.shape[0]
    flat_z = torch.cat([bottleneck.reshape(batch_size, -1)] +
                       [s.reshape(batch_size, -1) for s in skip_connections], dim=1)
    flat_v = torch.cat([v_bottleneck.reshape(batch_size, -1)] +
                       [v.reshape(batch_size, -1) for v in v_skips], dim=1)

    def flat_advance(flat_input):
        bn_size = bottleneck.numel() // batch_size
        bn = flat_input[:, :bn_size].reshape_as(bottleneck)
        skips, off = [], bn_size
        for s in skip_connections:
            sz = s.numel() // batch_size
            skips.append(flat_input[:, off:off + sz].reshape_as(s))
            off += sz
        bn_next, skips_next = model.F(bn, skips)
        return torch.cat([bn_next.reshape(batch_size, -1)] +
                         [s.reshape(batch_size, -1) for s in skips_next], dim=1)

    _, Jv = jvp(flat_advance, (flat_z,), (flat_v,))
    if norm:
        _, pullback = vjp(flat_advance, flat_z)
        JTJv = pullback(Jv)[0]
        JT_v = pullback(flat_v)[0]
        _, JJTv = jvp(flat_advance, (flat_z,), (JT_v,))
        return JTJv - JJTv
    return Jv


def commutativity_penalty(model, bn_t, skips_t, bn_tp1, skips_tp1):
    batch_size = bn_t.shape[0]
    v_bn   = torch.randn_like(bn_t)
    v_skip = [torch.randn_like(s) for s in skips_t]

    Jv_tp1 = latent_jvp(model, bn_tp1, skips_tp1, v_bn, v_skip)
    bn_size = bn_t.numel() // batch_size
    v_bn_a  = Jv_tp1[:, :bn_size].reshape_as(bn_t)
    off, v_skip_a = bn_size, []
    for s in skips_t:
        sz = s.numel() // batch_size
        v_skip_a.append(Jv_tp1[:, off:off + sz].reshape_as(s))
        off += sz
    Jt_Jtp1_v = latent_jvp(model, bn_t, skips_t, v_bn_a, v_skip_a)

    Jv_t = latent_jvp(model, bn_t, skips_t, v_bn, v_skip)
    v_bn_b = Jv_t[:, :bn_size].reshape_as(bn_t)
    off, v_skip_b = bn_size, []
    for s in skips_t:
        sz = s.numel() // batch_size
        v_skip_b.append(Jv_t[:, off:off + sz].reshape_as(s))
        off += sz
    Jtp1_Jt_v = latent_jvp(model, bn_tp1, skips_tp1, v_bn_b, v_skip_b)

    commutator = Jt_Jtp1_v - Jtp1_Jt_v
    penalty    = commutator.pow(2).sum(dim=1)
    norm_pen   = latent_jvp(model, bn_t, skips_t, v_bn, v_skip, norm=True)
    norm_pen   = norm_pen.pow(2).sum(dim=1)
    return (penalty + norm_pen).mean()


# ===========================================================================
# Rollout / evaluation
# ===========================================================================

@torch.no_grad()
def rollout(model, x0, steps):
    model.eval()
    preds = [x0]
    x = x0
    for _ in range(steps):
        x, _ = model(x)
        preds.append(x)
    return torch.stack(preds, dim=1)


def normalised_mse_per_step(pred, true):
    return (pred - true).pow(2).mean(dim=(-2, -1)).mean(dim=0).cpu().numpy()


def evaluate_rollout(model, test_traj, horizons, device):
    max_h = max(horizons)
    assert test_traj.shape[1] > max_h
    traj = torch.tensor(test_traj[:, :max_h + 1], dtype=torch.float32, device=device).unsqueeze(2)
    pred = rollout(model, traj[:, 0], max_h)
    return {h: normalised_mse_per_step(pred[:, :h + 1], traj[:, :h + 1])[1:] for h in horizons}


@torch.no_grad()
def run_rollout_for_viz(model, test_traj, n_steps, traj_idx, device):
    n = min(n_steps, test_traj.shape[1] - 1)
    traj = torch.tensor(test_traj[traj_idx:traj_idx + 1, :n + 1],
                        dtype=torch.float32, device=device)
    pred = rollout(model, traj[:, 0].unsqueeze(1), n)
    pred_np = pred[0, :, 0].cpu().numpy()
    true_np = traj[0].cpu().numpy()
    return pred_np, true_np, np.abs(pred_np - true_np)


# ===========================================================================
# Training
# ===========================================================================

def train_model(model, train_traj, valid_traj, ckpt_path, log,
                epochs=400, batch_size=128, lr=3e-4, lambda_comm=1e-4,
                use_commutativity=False, comm_every=10, device='cpu'):
    train_loader = DataLoader(PDEDataset(train_traj), batch_size=batch_size,
                              shuffle=True, num_workers=0,
                              pin_memory=(device == 'cuda'))
    valid_loader = DataLoader(PDEDataset(valid_traj), batch_size=batch_size,
                              shuffle=False, num_workers=0,
                              pin_memory=(device == 'cuda'))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs * len(train_loader), eta_min=1e-7)

    history = {'loss': [], 'mse': [], 'commutativity': [], 'lr': []}
    best_val = float('inf')

    for epoch in trange(epochs, desc='Training'):
        model.train()
        agg = {'loss': 0.0, 'mse': 0.0, 'commutativity': 0.0}
        n_batches = 0
        for batch_idx, (x, y, xn, yn) in enumerate(train_loader):
            x, y, xn, yn = x.to(device), y.to(device), xn.to(device), yn.to(device)
            opt.zero_grad()

            pred, _ = model(x)
            loss_mse = F.mse_loss(pred, y[:, 0])
            loss = loss_mse

            comm_loss = torch.tensor(0.0, device=device)
            if use_commutativity and (batch_idx % comm_every == 0):
                z_t,   skip_t   = model.encode(xn)
                yn_in           = model.decode(z_t, skip_t)
                z_tp1, skip_tp1 = model.encode(yn_in)
                comm_loss = commutativity_penalty(model, z_t, skip_t, z_tp1, skip_tp1)
                loss = loss + lambda_comm * comm_loss

            loss.backward()
            opt.step()
            scheduler.step()

            agg['loss']          += loss.item()
            agg['mse']           += loss_mse.item()
            agg['commutativity'] += comm_loss.item()
            n_batches += 1

        for k in agg:
            history[k].append(agg[k] / n_batches)
        history['lr'].append(scheduler.get_last_lr()[0])

        if (epoch + 1) % 10 == 0:
            log.info(f"epoch {epoch:4d}/{epochs}  "
                     f"loss={history['loss'][-1]:.4e}  "
                     f"mse={history['mse'][-1]:.4e}  "
                     f"comm={history['commutativity'][-1]:.4e}  "
                     f"lr={history['lr'][-1]:.2e}")
            val = validate(model, valid_loader, device)
            log.info(f"    valid_loss={val:.4e}")
            if val < best_val:
                best_val = val
                save_checkpoint(model, opt, scheduler, epoch, val, ckpt_path)
                log.info(f"    saved best → {ckpt_path}")
    return history


@torch.no_grad()
def validate(model, valid_loader, device):
    model.eval()
    total, n = 0.0, 0
    for x, y, _, _ in valid_loader:
        x, y = x.to(device), y.to(device)
        pred, _ = model(x)
        total += F.mse_loss(pred, y[:, 0]).item()
        n += 1
    return total / max(n, 1)


# ===========================================================================
# Plotting
# ===========================================================================

def plot_rollout_nmse(rollout_results, horizons, save_path):
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, res in rollout_results.items():
        ax.plot(np.arange(1, max(horizons) + 1), res[max(horizons)], lw=2, label=name)
    ax.set_xlabel('rollout step')
    ax.set_ylabel('normalised MSE')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_rollout_snapshots(rollout_data, save_path,
                           x_coords=None, t_coords=None, n_profile_times=5):
    names    = list(rollout_data.keys())
    n_models = len(names)
    true_ref = rollout_data[names[0]][1]
    T, N = true_ref.shape

    x0, x1 = (float(x_coords[0]), float(x_coords[-1])) if x_coords is not None else (0, N)
    t0, t1 = (float(t_coords[0]), float(t_coords[-1])) if t_coords is not None else (0, T)

    snap_idx = [int(T * (k + 1) / (n_profile_times + 1)) for k in range(n_profile_times)]

    all_fields = np.stack([d[1] for d in rollout_data.values()])
    all_errors = np.stack([d[2] for d in rollout_data.values()])
    field_norm = mcolors.TwoSlopeNorm(vmin=float(all_fields.min()),
                                      vcenter=0.0, vmax=float(all_fields.max()))
    err_vmax = float(all_errors.max())

    n_cols = max(3, n_profile_times)
    fig, axes = plt.subplots(n_models + 1, n_cols,
                             figsize=(4.5 * n_cols, 4.5 * (n_models + 1)),
                             squeeze=False)

    for i, name in enumerate(names):
        pred_np, true_np, err_np = rollout_data[name]
        for j, (data, cmap, norm, title) in enumerate([
            (true_np, 'PuOr_r', field_norm, 'ground truth'),
            (pred_np, 'PuOr_r', field_norm, f'prediction ({name})'),
            (err_np,  'hot',    None,        f'|error| ({name})'),
        ]):
            ax = axes[i, j]
            kw = dict(aspect='auto', origin='lower',
                      extent=[x0, x1, t0, t1], cmap=cmap)
            im = ax.imshow(data, norm=norm, **kw) if norm is not None \
                else ax.imshow(data, vmin=0.0, vmax=err_vmax, **kw)
            plt.colorbar(im, ax=ax)
            ax.set_title(title); ax.set_xlabel('x'); ax.set_ylabel('t')
        for j in range(3, n_cols):
            axes[i, j].set_visible(False)

    palette = ['#E07B39', '#4878CF', '#6ACC65', '#B47CC7', '#D65F5F']
    x_plot  = x_coords if x_coords is not None else np.arange(N)
    for k, s in enumerate(snap_idx):
        ax = axes[n_models, k]
        ax.plot(x_plot, true_ref[s], color='black', lw=2.0, ls='--', label='GT')
        for vi, name in enumerate(names):
            ax.plot(x_plot, rollout_data[name][0][s],
                    color=palette[vi % len(palette)], lw=1.5, label=name)
        ax.set_title(f't index = {s}')
        ax.grid(True, alpha=0.3)
        if k == 0:
            ax.legend(fontsize=9)
    for k in range(n_profile_times, n_cols):
        axes[n_models, k].set_visible(False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


# ===========================================================================
# Main
# ===========================================================================

def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument('--data_path', type=str, default='./data/kdv_dataset.npz')
    p.add_argument('--log_root',  type=str, default='./logs')
    p.add_argument('--ckpt_root', type=str, default='./checkpoints')

    p.add_argument('--N',                type=int, default=256)
    p.add_argument('--modes',            type=int, default=64)
    p.add_argument('--width',            type=int, default=128)
    p.add_argument('--n_fno_layers',     type=int, default=2,
                   help='Leading plain-FNO blocks.')
    p.add_argument('--n_ufno_layers',    type=int, default=4,
                   help='Trailing U-FNO blocks (FNO + UNet path).')
    p.add_argument('--unet_depth',       type=int, default=2,
                   help="Downsampling levels in each U-FNO block's UNet path.")
    p.add_argument('--unet_kernel_size', type=int, default=3)
    p.add_argument('--n_encoder_layers', type=int, default=None,
                   help="Number of leading blocks forming the encoder. "
                        "Default: (n_fno_layers + n_ufno_layers) // 2.")
    p.add_argument('--activation',       type=str, default='gelu',
                   choices=['relu', 'gelu', 'silu'])
    p.add_argument('--dropout',          type=float, default=0.0)

    p.add_argument('--train',         action='store_true')
    p.add_argument('--variant',       type=str, default='commutativity',
                   choices=['baseline', 'commutativity'])
    p.add_argument('--epochs',        type=int,   default=500)
    p.add_argument('--batch_size',    type=int,   default=256)
    p.add_argument('--lr',            type=float, default=3e-4)
    p.add_argument('--lambda_comm',   type=float, default=1e-4)
    p.add_argument('--comm_every',    type=int,   default=10)

    p.add_argument('--rollout_steps', type=int, nargs='+',
                   default=[10, 25, 50, 80, 100, 120, 140, 160, 190])

    p.add_argument('--eval_only',     action='store_true')
    p.add_argument('--ckpt_paths',    type=str, nargs='+', default=[],
                   metavar='NAME:PATH')
    p.add_argument('--traj_indices',  type=int, nargs='+', default=[0])
    return p.parse_args()


def main():
    args = parse_args()
    log_dir, ckpt_dir, run_id = create_run_dirs(args.log_root, args.ckpt_root)
    log = setup_logger(log_dir)
    log.info(f"run-id: {run_id}  log-dir: {log_dir}  ckpt-dir: {ckpt_dir}")
    log.info(f"args: {args}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log.info(f"device: {device}")

    data = np.load(args.data_path, allow_pickle=True)
    train_traj = data['train']
    valid_traj = data['val']
    test_traj  = data['test']
    x_coords   = data['x'] if 'x' in data.files else None
    t_coords   = data['t'] if 't' in data.files else None
    log.info(f"data: train={train_traj.shape}  val={valid_traj.shape}  "
             f"test={test_traj.shape}")

    cfg = UFNOConfig(
        spatial_size     = args.N,
        modes            = args.modes,
        width            = args.width,
        n_fno_layers     = args.n_fno_layers,
        n_ufno_layers    = args.n_ufno_layers,
        unet_depth       = args.unet_depth,
        unet_kernel_size = args.unet_kernel_size,
        activation       = args.activation,
        dropout          = args.dropout,
        n_encoder_layers = args.n_encoder_layers,
    )
    log.info(f"U-FNO config: {cfg}")

    if args.eval_only:
        if not args.ckpt_paths:
            raise SystemExit("--eval_only requires --ckpt_paths NAME:PATH ...")
        ckpt_map = {entry.split(':', 1)[0]: entry.split(':', 1)[1]
                    for entry in args.ckpt_paths}

        models = {}
        for name, path in ckpt_map.items():
            log.info(f"loading '{name}' from {path}")
            m = UFNODynamics(cfg).to(device)
            load_checkpoint(path, m); m.eval()
            models[name] = m

        max_h = test_traj.shape[1] - 1
        horizons = sorted(set(args.rollout_steps + [max_h]))
        horizons = [h for h in horizons if h <= max_h]

        results = {}
        for name, m in models.items():
            res = evaluate_rollout(m, test_traj, horizons, device)
            results[name] = res
            log.info(f"  {name}: final nMSE={res[max(horizons)][-1]:.5f}")

        np.savez(Path(log_dir) / 'eval_metrics.npz',
                 horizons=np.array(horizons),
                 **{f'nmse_{n}': r[max(horizons)] for n, r in results.items()})
        plot_rollout_nmse(results, horizons,
                          str(Path(log_dir) / 'rollout_nmse.svg'))

        for traj_idx in args.traj_indices:
            if traj_idx >= test_traj.shape[0]:
                continue
            data_viz = {n: run_rollout_for_viz(m, test_traj, max_h, traj_idx, device)
                        for n, m in models.items()}
            plot_rollout_snapshots(
                data_viz,
                str(Path(log_dir) / f'snapshots_traj{traj_idx}.svg'),
                x_coords=x_coords, t_coords=t_coords,
            )
        log.info("eval-only done")
        return

    if not args.train:
        raise SystemExit("Pass --train or --eval_only")

    variant_dir = Path(ckpt_dir) / args.variant
    variant_dir.mkdir(exist_ok=True, parents=True)
    ckpt_path = variant_dir / 'best.pth'

    log.info(f"training variant: {args.variant}")
    model = UFNODynamics(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log.info(f"U-FNO parameters: {n_params/1e6:.2f}M")

    train_model(
        model, train_traj, valid_traj, ckpt_path, log,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        lambda_comm=args.lambda_comm, comm_every=args.comm_every,
        use_commutativity=(args.variant == 'commutativity'),
        device=device,
    )

    log.info("evaluating final model on test set")
    load_checkpoint(str(ckpt_path), model)
    horizons = args.rollout_steps
    results = evaluate_rollout(model, test_traj, horizons, device)
    for h in horizons:
        log.info(f"  horizon={h:4d}  final nMSE={results[h][-1]:.5f}  "
                 f"mean nMSE={results[h].mean():.5f}")
    np.savez(Path(log_dir) / 'eval_metrics.npz',
             horizons=np.array(horizons),
             **{f'nmse_{h}': results[h] for h in horizons})


if __name__ == '__main__':
    main()
