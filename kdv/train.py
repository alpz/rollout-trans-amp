"""
KdV UNet: training and evaluation
==================================
1D UNet autoregressive rollout model for the Korteweg–de Vries equation,
trained either as a baseline or with the latent-Jacobian commutativity
regularization described in the paper.

Training
--------
    python train.py --train --variant baseline      --data_path ./data/kdv_dataset.npz
    python train.py --train --variant commutativity --data_path ./data/kdv_dataset.npz

Evaluation only (loading existing checkpoints)
----------------------------------------------
    python train.py --eval_only \
        --ckpt_paths baseline:./checkpoints/0/baseline/best.pth \
                     commutativity:./checkpoints/0/commutativity/best.pth

The dataset ``.npz`` is the file produced by ``generate_data.py``.
"""

from __future__ import annotations

import argparse
import os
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


SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ===========================================================================
# Dataset
# ===========================================================================

class PDEDataset(Dataset):
    """Pairs of consecutive snapshots; a second random pair is also returned
    for the commutativity regularizer."""

    def __init__(self, traj: np.ndarray):
        self.x = traj[:, :-1]
        self.y = traj[:,  1:]
        self.x = self.x.reshape(-1, self.x.shape[-1])
        self.y = self.y.reshape(-1, self.y.shape[-1])
        self.x = torch.tensor(self.x, dtype=torch.float32).unsqueeze(1)        # (N,1,L)
        self.y = torch.tensor(self.y, dtype=torch.float32).unsqueeze(1).unsqueeze(1)  # (N,1,1,L)

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        new_idx = np.random.randint(0, self.x.shape[0])
        return self.x[idx], self.y[idx], self.x[new_idx], self.y[new_idx]


# ===========================================================================
# UNet
# ===========================================================================

@dataclass
class UNetConfig:
    spatial_size:    int = 256
    base_channels:   int = 32
    channel_mults:   Tuple[int, ...] = (1, 2, 4, 8)
    depth:           int = 4
    kernel_size:     int = 5
    use_skip:        bool = True
    latent_channels: Optional[int] = None
    norm_type:       str = 'none'
    activation:      str = 'silu'
    dropout:         float = 0.0

    def __post_init__(self):
        assert len(self.channel_mults) == self.depth
        assert self.spatial_size % (2 ** self.depth) == 0
        if self.latent_channels is None:
            self.latent_channels = self.base_channels * self.channel_mults[-1]


def _make_norm(norm_type, n_channels):
    if norm_type == 'group':
        n_groups = min(8, n_channels)
        while n_channels % n_groups != 0:
            n_groups //= 2
        return nn.GroupNorm(n_groups, n_channels)
    if norm_type == 'batch':    return nn.BatchNorm1d(n_channels)
    if norm_type == 'instance': return nn.InstanceNorm1d(n_channels, affine=True)
    if norm_type == 'none':     return nn.Identity()
    raise ValueError(f"Unknown norm_type: {norm_type}")


def _make_act(act):
    return {'relu': nn.ReLU, 'gelu': nn.GELU, 'silu': nn.SiLU}[act]()


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, cfg: UNetConfig):
        super().__init__()
        pad = cfg.kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch,  out_ch, cfg.kernel_size, padding=pad, padding_mode='circular')
        self.conv2 = nn.Conv1d(out_ch, out_ch, cfg.kernel_size, padding=pad, padding_mode='circular')
        self.norm1 = _make_norm(cfg.norm_type, out_ch)
        self.norm2 = _make_norm(cfg.norm_type, out_ch)
        self.act   = _make_act(cfg.activation)
        self.proj  = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        residual = self.proj(x)
        x = self.act(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        return x + residual


class UNetDynamics(nn.Module):
    """1D UNet: x_t (B,1,L) → x_{t+1} (B,1,L).

    The latent advance operator F = encode∘decode acts on the bottleneck
    feature map and is the operator the JVP-based regularizer sees.
    """

    def __init__(self, cfg: UNetConfig):
        super().__init__()
        self.cfg = cfg
        enc_channels = [cfg.base_channels * m for m in cfg.channel_mults]

        self.enc_blocks = nn.ModuleList()
        self.downs      = nn.ModuleList()
        self.act        = _make_act(cfg.activation)

        in_ch = 1
        for i, out_ch in enumerate(enc_channels):
            self.enc_blocks.append(ConvBlock(in_ch, out_ch, cfg))
            if i < cfg.depth - 1:
                self.downs.append(nn.Conv1d(out_ch, out_ch, 2, stride=2))
            in_ch = out_ch

        bot_ch = cfg.latent_channels
        self.bottleneck_in  = ConvBlock(enc_channels[-1], bot_ch, cfg)
        self.bottleneck_out = nn.Conv1d(bot_ch, enc_channels[-1], 3, padding=1, padding_mode='circular')
        self.drop = nn.Dropout(cfg.dropout) if cfg.dropout > 0 else nn.Identity()

        dec_channels   = list(reversed(enc_channels))
        self.ups       = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        in_ch = dec_channels[0]
        for i in range(cfg.depth - 1):
            out_ch = dec_channels[i + 1]
            self.ups.append(nn.ConvTranspose1d(in_ch, out_ch, 2, stride=2))
            skip_factor = 2 if cfg.use_skip else 1
            self.dec_blocks.append(ConvBlock(out_ch * skip_factor, out_ch, cfg))
            in_ch = out_ch

        self.head = nn.Conv1d(dec_channels[-1], 1, 1)
        self._skips: List[torch.Tensor] = []

    def encode(self, x):
        self._skips = []
        for i, block in enumerate(self.enc_blocks):
            x = block(x)
            if i < self.cfg.depth - 1:
                self._skips.append(x)
                x = self.act(x)
                x = self.downs[i](x)
            else:
                x = self.act(x)
        z = self.bottleneck_in(self.drop(x))
        x = self.bottleneck_out(z)
        return x, []

    def decode(self, z, skip_last):
        x = z
        skips = list(reversed(self._skips))
        skips = [self.act(s) for s in skips]
        for i, (up, block) in enumerate(zip(self.ups, self.dec_blocks)):
            x = up(x)
            if self.cfg.use_skip and i < len(skips):
                x = torch.cat([x, skips[i]], dim=1)
            x = block(x)
            x = self.act(x)
        return self.head(x)

    def F(self, z, skip_last):
        return self.encode(self.decode(z, skip_last))

    def forward(self, x):
        z, skip = self.encode(x)
        x_next  = self.decode(z, skip)
        return x_next, z


# ===========================================================================
# JVP-based commutativity regularizer
# ===========================================================================

def latent_jvp(model, bottleneck, skip_connections, v_bottleneck, v_skips, norm=False):
    """Forward JVP through the latent advance operator F. If ``norm=True``
    additionally compute the (J^T J − J J^T) v term used in the
    self-adjointness penalty."""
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
    """Estimate ‖[J_t, J_{t+1}] v‖² + ‖(J^T J − J J^T) v‖² for a random v."""
    batch_size = bn_t.shape[0]
    v_bn   = torch.randn_like(bn_t)
    v_skip = [torch.randn_like(s) for s in skips_t]

    # J_{t+1} v
    Jv_tp1 = latent_jvp(model, bn_tp1, skips_tp1, v_bn, v_skip)
    bn_size = bn_t.numel() // batch_size
    v_bn_a  = Jv_tp1[:, :bn_size].reshape_as(bn_t)
    off, v_skip_a = bn_size, []
    for s in skips_t:
        sz = s.numel() // batch_size
        v_skip_a.append(Jv_tp1[:, off:off + sz].reshape_as(s))
        off += sz

    Jt_Jtp1_v = latent_jvp(model, bn_t,   skips_t,   v_bn_a, v_skip_a)

    # J_t v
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
    return torch.stack(preds, dim=1)   # (B, steps+1, 1, L)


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
    pred_np  = pred[0, :, 0].cpu().numpy()
    true_np  = traj[0].cpu().numpy()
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
                comm_loss = commutativity_penalty(model, z_t, skip_t,
                                                  z_tp1, skip_tp1)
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
    names = list(rollout_data.keys())
    n_models = len(names)
    true_ref = rollout_data[names[0]][1]
    T, N = true_ref.shape

    x0, x1  = (float(x_coords[0]), float(x_coords[-1])) if x_coords is not None else (0, N)
    t0, t1  = (float(t_coords[0]), float(t_coords[-1])) if t_coords is not None else (0, T)

    snap_idx = [int(T * (k + 1) / (n_profile_times + 1)) for k in range(n_profile_times)]

    all_fields = np.stack([d[1] for d in rollout_data.values()])
    all_errors = np.stack([d[2] for d in rollout_data.values()])
    field_norm = mcolors.TwoSlopeNorm(vmin=float(all_fields.min()),
                                      vcenter=0.0,
                                      vmax=float(all_fields.max()))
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
            ax.set_title(title)
            ax.set_xlabel('x'); ax.set_ylabel('t')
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

    p.add_argument('--data_path',     type=str, default='./data/kdv_dataset.npz')
    p.add_argument('--log_root',      type=str, default='./logs')
    p.add_argument('--ckpt_root',     type=str, default='./checkpoints')

    p.add_argument('--N',             type=int, default=256)
    p.add_argument('--base_channels', type=int, default=32)
    p.add_argument('--channel_mults', type=int, nargs='+', default=[1, 2, 4, 8])
    p.add_argument('--kernel_size',   type=int, default=5)
    p.add_argument('--norm_type',     type=str, default='none',
                   choices=['group', 'batch', 'instance', 'none'])
    p.add_argument('--activation',    type=str, default='silu',
                   choices=['relu', 'gelu', 'silu'])
    p.add_argument('--no_skip',       action='store_true')

    p.add_argument('--train',         action='store_true', help='Run training.')
    p.add_argument('--variant',       type=str, default='commutativity',
                   choices=['baseline', 'commutativity'])
    p.add_argument('--epochs',        type=int,   default=400)
    p.add_argument('--batch_size',    type=int,   default=128)
    p.add_argument('--lr',            type=float, default=3e-4)
    p.add_argument('--lambda_comm',   type=float, default=1e-4)
    p.add_argument('--comm_every',    type=int,   default=10)

    p.add_argument('--rollout_steps', type=int, nargs='+',
                   default=[10, 25, 50, 80, 100, 120, 140, 160, 190])

    p.add_argument('--eval_only',     action='store_true')
    p.add_argument('--ckpt_paths',    type=str, nargs='+', default=[],
                   metavar='NAME:PATH',
                   help="Checkpoints for --eval_only as NAME:PATH pairs.")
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

    cfg = UNetConfig(
        spatial_size  = args.N,
        base_channels = args.base_channels,
        channel_mults = tuple(args.channel_mults),
        depth         = len(args.channel_mults),
        kernel_size   = args.kernel_size,
        use_skip      = not args.no_skip,
        norm_type     = args.norm_type,
        activation    = args.activation,
    )
    log.info(f"unet config: {cfg}")

    if args.eval_only:
        # Load named checkpoints
        if args.ckpt_paths:
            ckpt_map = {}
            for entry in args.ckpt_paths:
                name, path = entry.split(':', 1)
                ckpt_map[name] = path
        else:
            raise SystemExit("--eval_only requires --ckpt_paths NAME:PATH ...")

        models = {}
        for name, path in ckpt_map.items():
            log.info(f"loading '{name}' from {path}")
            m = UNetDynamics(cfg).to(device)
            load_checkpoint(path, m)
            m.eval()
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
        raise SystemExit("Pass --train, --eval_only, or both.")

    variant_dir = Path(ckpt_dir) / args.variant
    variant_dir.mkdir(exist_ok=True, parents=True)
    ckpt_path = variant_dir / 'best.pth'

    log.info(f"training variant: {args.variant}")
    model = UNetDynamics(cfg).to(device)
    history = train_model(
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
