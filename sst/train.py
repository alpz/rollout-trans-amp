"""
Full-Field SST UNet: training and evaluation
=============================================
2D UNet autoregressive rollout model on the NOAA OISST weekly SST field
padded to (192, 384). Trained either as a baseline or with the latent-Jacobian
commutativity regularization described in the paper.

    input:  (B, k_in, 192, 384)  k consecutive global SST frames (normalised)
    output: (B, 1,    192, 384)  next global SST frame

Training
--------
    python train.py --train --eval \\
                    --nc_path ./data/sst.wkmean.1990-present.nc

    python train.py --train --eval --comm_reg \\
                    --nc_path ./data/sst.wkmean.1990-present.nc

Evaluation only
---------------
    python train.py --eval_only \\
                    --nc_path ./data/sst.wkmean.1990-present.nc \\
                    --ckpt_paths baseline:Baseline:./checkpoints/0/best.pth \\
                                 comm:Commutativity:./checkpoints/1/best.pth
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import jvp, vjp
from torch.utils.data import DataLoader
from tqdm import trange

from sst_data import load_datasets, get_land_mask
from utils import setup_logger, create_run_dirs, save_checkpoint, load_checkpoint


# ─────────────────────────────────────────────
# UNet building blocks
# ─────────────────────────────────────────────

class ConvBlock(nn.Module):
    """Two conv layers with GroupNorm + GELU + residual skip."""
    def __init__(self, in_ch, out_ch, groups=8):
        super().__init__()
        g = lambda ch: min(groups, ch)
        self.net = nn.Sequential(
            nn.Conv2d(in_ch,  out_ch, 3, padding=1, padding_mode='zeros'),
            nn.GroupNorm(g(out_ch), out_ch), nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, padding_mode='zeros'),
            nn.GroupNorm(g(out_ch), out_ch), nn.GELU(),
        )
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        return self.net(x) + self.skip(x)


class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = ConvBlock(in_ch, out_ch)
        self.pool  = nn.AvgPool2d(2)

    def forward(self, x):
        x = self.block(x)
        return self.pool(x), x


class Up(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up    = nn.ConvTranspose2d(in_ch, in_ch, kernel_size=2, stride=2)
        self.block = ConvBlock(in_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear',
                              align_corners=False)
        return self.block(torch.cat([x, skip], dim=1))


class UNet(nn.Module):
    """UNet on the padded full-field grid. depth=4 on 192x384 → bottleneck 12x24."""
    def __init__(self, k_in=1, base_ch=64, depth=4):
        super().__init__()
        chs = [base_ch * (2 ** i) for i in range(depth)]
        self.downs = nn.ModuleList()
        in_ch = k_in
        for ch in chs:
            self.downs.append(Down(in_ch, ch))
            in_ch = ch
        self.bottleneck = ConvBlock(chs[-1], chs[-1])
        self.ups = nn.ModuleList()
        for i in range(depth - 1, 0, -1):
            self.ups.append(Up(chs[i], chs[i - 1], chs[i - 1]))
        self.head = nn.Conv2d(chs[0], 1, kernel_size=1)

    def encode(self, x):
        skips = []
        for down in self.downs:
            x, skip = down(x)
            skips.append(skip)
        return self.bottleneck(x), skips

    def decode(self, x, skips_in):
        for up, skip in zip(self.ups, reversed(skips_in[:-1])):
            x = up(x, skip)
        return self.head(x)

    def forward(self, x):
        x, skips = self.encode(x)
        return self.decode(x, skips)

    def F(self, z, skip_last):
        return self.encode(self.decode(z, skip_last))


# ─────────────────────────────────────────────
# JVP-based commutativity regularizer
# ─────────────────────────────────────────────

def latent_jvp(adv_model, bottleneck, skip_connections,
               v_bottleneck, v_skips, norm=False):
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
        bn_next, skips_next = adv_model(bn, skips)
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


def commutativity_penalty(adv_t, adv_tp1, bn_t, skips_t, bn_tp1, skips_tp1):
    batch_size = bn_t.shape[0]
    v_bn   = torch.randn_like(bn_t)
    v_skip = [torch.randn_like(s) for s in skips_t]

    Jv_tp1 = latent_jvp(adv_tp1, bn_tp1, skips_tp1, v_bn, v_skip)
    bn_size = bn_t.numel() // batch_size
    v_bn_a = Jv_tp1[:, :bn_size].reshape_as(bn_t)
    off, v_skip_a = bn_size, []
    for s in skips_t:
        sz = s.numel() // batch_size
        v_skip_a.append(Jv_tp1[:, off:off + sz].reshape_as(s))
        off += sz
    Jt_Jtp1_v = latent_jvp(adv_t, bn_t, skips_t, v_bn_a, v_skip_a)

    Jv_t = latent_jvp(adv_t, bn_t, skips_t, v_bn, v_skip)
    v_bn_b = Jv_t[:, :bn_size].reshape_as(bn_t)
    off, v_skip_b = bn_size, []
    for s in skips_t:
        sz = s.numel() // batch_size
        v_skip_b.append(Jv_t[:, off:off + sz].reshape_as(s))
        off += sz
    Jtp1_Jt_v = latent_jvp(adv_tp1, bn_tp1, skips_tp1, v_bn_b, v_skip_b)

    commutator = Jt_Jtp1_v - Jtp1_Jt_v
    penalty    = commutator.pow(2).sum(dim=1)
    norm_pen   = latent_jvp(adv_t, bn_t, skips_t, v_bn, v_skip, norm=True)
    norm_pen   = norm_pen.pow(2).sum(dim=1)
    return penalty.mean(), norm_pen.mean()


# ─────────────────────────────────────────────
# Trainer
# ─────────────────────────────────────────────

class Trainer:
    def __init__(self, model, device, log,
                 lr=1e-4, wd=1e-5, epochs=200,
                 apply_comm_reg=False,
                 comm_weight=1e-7, norm_weight=1e-7,
                 comm_subset=5, comm_every=5):
        self.model     = model.to(device)
        self.device    = device
        self.log       = log
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                           weight_decay=wd)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=epochs, eta_min=1e-7)
        self.history = {'train': [], 'val': []}
        self.comm_weight    = comm_weight
        self.norm_weight    = norm_weight
        self.apply_comm_reg = apply_comm_reg
        self.comm_subset    = comm_subset
        self.comm_every     = comm_every

    def comm_reg(self, xn, yn):
        # JVP through the full 192×384 latent advance is memory-hungry,
        # restrict the regularizer to a small sub-batch each call.
        xn = xn[:self.comm_subset]
        yn = yn[:self.comm_subset]
        z_t,   skip_t   = self.model.encode(xn)
        z_tp1, skip_tp1 = self.model.encode(yn)
        adv = lambda z, s: self.model.F(z, s)
        comm_loss, norm_loss = commutativity_penalty(
            adv, adv, z_t, skip_t, z_tp1, skip_tp1)
        return self.comm_weight * comm_loss + self.norm_weight * norm_loss

    def _epoch(self, loader, train):
        self.model.train(train)
        metrics = {'loss': 0.0, 'comm': 0.0}
        with torch.set_grad_enabled(train):
            for batch_idx, (x, y, xn, yn) in enumerate(loader):
                x, y   = x.to(self.device),  y.to(self.device)
                xn, yn = xn.to(self.device), yn.to(self.device)
                pred = self.model(x)
                loss = F.mse_loss(pred, y)
                if train:
                    self.optimizer.zero_grad()
                    if self.apply_comm_reg and (batch_idx % self.comm_every == 0):
                        reg_loss = self.comm_reg(x, xn)
                        loss = loss + reg_loss
                        metrics['comm'] += reg_loss.item() * x.size(0)
                    loss.backward()
                    self.optimizer.step()
                metrics['loss'] += loss.item() * x.size(0)
        n = len(loader.dataset)
        return metrics['loss'] / n, metrics['comm'] / n

    def fit(self, train_loader, val_loader, epochs, ckpt_path):
        best_val = float('inf')
        for ep in trange(1, epochs + 1, desc='Training'):
            tr,  tr_comm  = self._epoch(train_loader, train=True)
            val, val_comm = self._epoch(val_loader,   train=False)
            self.scheduler.step()
            self.history['train'].append(tr)
            self.history['val'].append(val)

            if val < best_val:
                best_val = val
                save_checkpoint(self.model, self.optimizer, self.scheduler,
                                ep, val, ckpt_path)

            if ep % 10 == 0 or ep == 1:
                lr = self.optimizer.param_groups[0]['lr']
                self.log.info(f"  [{ep:4d}/{epochs}]  train={tr:.4e}  "
                              f"val={val:.4e}  train_comm={tr_comm:.4e}  "
                              f"val_comm={val_comm:.4e}  lr={lr:.2e}  "
                              f"best={best_val:.4e}")
        return self.history


# ─────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────

@torch.no_grad()
def rollout(model, ic_frames, n_steps, device):
    model.eval()
    buf = torch.from_numpy(ic_frames).float().unsqueeze(0).to(device)
    preds = []
    for _ in range(n_steps):
        out = model(buf)
        preds.append(out.squeeze(0).cpu().numpy())
        buf = torch.cat([buf[:, 1:], out], dim=1)
    return np.concatenate(preds, axis=0)


def evaluate_test_set(model, dataset, device, n_steps, log=None):
    """Single deterministic rollout from the first frame of the test split."""
    k_in    = dataset.k_in
    T       = dataset.data.shape[0]
    n_steps = min(n_steps, T - k_in)
    ic    = dataset.data[0 : k_in]
    truth = dataset.data[k_in : k_in + n_steps]
    pred  = rollout(model, ic, n_steps, device)
    rmse  = np.array([np.sqrt(np.mean((pred[t] - truth[t]) ** 2))
                      for t in range(n_steps)])
    if log is not None:
        log.info(f"rollout RMSE  steps={n_steps}  "
                 f"final={rmse[-1]:.4f}  mean={rmse.mean():.4f}")
    return rmse


@torch.no_grad()
def run_rollout_for_viz(model, dataset, n_steps, device):
    k_in    = dataset.k_in
    T       = dataset.data.shape[0]
    n_steps = min(n_steps, T - k_in)
    ic    = dataset.data[0 : k_in]
    truth = dataset.data[k_in : k_in + n_steps]
    pred  = rollout(model, ic, n_steps, device)
    return pred, truth, np.abs(pred - truth)


# ─────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────

def _overlay_land(ax, land_mask):
    if land_mask is None:
        return
    overlay = np.zeros((*land_mask.shape, 4), dtype=np.float32)
    overlay[land_mask] = [0.35, 0.35, 0.35, 1.0]
    ax.imshow(overlay, origin='lower', interpolation='nearest')


def plot_training(history, save_path):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(history['train'], label='train')
    ax.semilogy(history['val'],   label='val')
    ax.set(xlabel='epoch', ylabel='MSE loss', title='SST full-field training')
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.close(fig)


def plot_rmse_curve(rmse, save_path):
    steps = np.arange(1, len(rmse) + 1)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(steps, rmse, 'b-o', ms=4, label='full-field UNet')
    ax.set(xlabel='rollout step (weeks)', ylabel='normalised RMSE',
           title='SST rollout RMSE vs step')
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.close(fig)


def plot_rmse_comparison(rmse_data, save_path):
    palette = ['#4878CF', '#D65F5F', '#6ACC65', '#B47CC7', '#E07B39', '#888888']
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (name, (mu, std)) in enumerate(rmse_data.items()):
        steps = np.arange(1, len(mu) + 1)
        c = palette[i % len(palette)]
        ax.plot(steps, mu, color=c, lw=2.0, label=name)
        ax.fill_between(steps, mu - std, mu + std, color=c, alpha=0.15)
    ax.set_xlabel('rollout step (weeks)'); ax.set_ylabel('normalised RMSE')
    ax.set_title('SST rollout RMSE comparison')
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_comparison_2d(rollout_data, save_path,
                       snap_start=5, n_snaps=5, cmap='coolwarm', land_mask=None):
    names    = list(rollout_data.keys())
    T        = rollout_data[names[0]][1].shape[0]
    truth_ref = rollout_data[names[0]][1]

    start = min(snap_start - 1, T - 1)
    snap_times = [start + int((T - 1 - start) * k / max(n_snaps - 1, 1))
                  for k in range(n_snaps)]
    snap_times = [min(s, T - 1) for s in snap_times]
    n_cols = len(snap_times)

    vmax_f   = float(np.abs(truth_ref[snap_times]).max()) or 1e-6
    err_vmax = float(np.stack([d[2][snap_times]
                               for d in rollout_data.values()]).max()) or 1e-6
    field_norm = mcolors.TwoSlopeNorm(vmin=-vmax_f, vcenter=0.0, vmax=vmax_f)

    n_rows = 1 + 2 * len(names)
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(3.2 * n_cols, 2.8 * n_rows),
                             squeeze=False)

    def _im(ax, data, cmap, norm=None, vmin=None, vmax=None):
        kw = dict(origin='lower', cmap=cmap, interpolation='nearest')
        im = ax.imshow(data, norm=norm, **kw) if norm is not None \
            else ax.imshow(data, vmin=vmin, vmax=vmax, **kw)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        return im

    for c, t in enumerate(snap_times):
        im = _im(axes[0, c], truth_ref[t], cmap, norm=field_norm)
        _overlay_land(axes[0, c], land_mask)
        axes[0, c].set_title(f't={t + 1} wk', fontsize=9)
    axes[0, 0].set_ylabel('ground\ntruth', fontsize=9)
    plt.colorbar(im, ax=axes[0, -1], fraction=0.046, pad=0.04)

    for mi, name in enumerate(names):
        pred_np, _, error_np = rollout_data[name]
        r_pred, r_err = 1 + 2 * mi, 2 + 2 * mi
        for c, t in enumerate(snap_times):
            im_p = _im(axes[r_pred, c], pred_np[t],  cmap, norm=field_norm)
            im_e = _im(axes[r_err,  c], error_np[t], 'hot', vmin=0.0, vmax=err_vmax)
            _overlay_land(axes[r_pred, c], land_mask)
            _overlay_land(axes[r_err,  c], land_mask)
        axes[r_pred, 0].set_ylabel(f'{name}\npred',    fontsize=9)
        axes[r_err,  0].set_ylabel(f'{name}\n|error|', fontsize=9)
        plt.colorbar(im_p, ax=axes[r_pred, -1], fraction=0.046, pad=0.04)
        plt.colorbar(im_e, ax=axes[r_err,  -1], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--nc_path',   type=str,
                   default='./data/sst.wkmean.1990-present.nc')
    p.add_argument('--log_root',  type=str, default='./logs')
    p.add_argument('--ckpt_root', type=str, default='./checkpoints')

    p.add_argument('--n_train', type=int, default=1200)
    p.add_argument('--n_val',   type=int, default=150)
    p.add_argument('--k_in',    type=int, default=1)

    p.add_argument('--base_ch', type=int, default=64)
    p.add_argument('--depth',   type=int, default=4)

    p.add_argument('--train',       action='store_true')
    p.add_argument('--epochs',      type=int,   default=200)
    p.add_argument('--batch',       type=int,   default=4)
    p.add_argument('--lr',          type=float, default=1e-4)
    p.add_argument('--wd',          type=float, default=1e-5)
    p.add_argument('--num_workers', type=int,   default=4)
    p.add_argument('--comm_reg',    action='store_true')
    p.add_argument('--comm_weight', type=float, default=1e-7)
    p.add_argument('--norm_weight', type=float, default=1e-7)

    p.add_argument('--eval',         action='store_true')
    p.add_argument('--n_steps',      type=int, default=376)
    p.add_argument('--eval_only',    action='store_true')
    p.add_argument('--ckpt_paths',   type=str, nargs='+', default=[],
                   metavar='NAME:PATH or NAME:LABEL:PATH')
    p.add_argument('--snap_start',   type=int, default=5)
    p.add_argument('--n_snaps',      type=int, default=5)
    p.add_argument('--cmap',         type=str, default='coolwarm')

    args = p.parse_args()
    if not (args.train or args.eval or args.eval_only):
        p.error("specify at least one of --train, --eval, or --eval_only")
    return args


def main():
    args = parse_args()
    log_dir, ckpt_dir, run_id = create_run_dirs(args.log_root, args.ckpt_root)
    log = setup_logger(log_dir)
    log.info(f"run-id: {run_id}  log-dir: {log_dir}  ckpt-dir: {ckpt_dir}")
    log.info(f"command: {' '.join(sys.argv)}")
    log.info(f"args: {args}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log.info(f"device: {device}")
    log.info(f"depth={args.depth}  base_ch={args.base_ch}  k_in={args.k_in}")
    log.info(f"bottleneck spatial size: "
             f"{192 // 2 ** args.depth} x {384 // 2 ** args.depth}")

    train_ds, val_ds, test_ds = load_datasets(
        args.nc_path, args.k_in,
        n_train=args.n_train, n_val=args.n_val, logger=log)

    try:
        land_mask = get_land_mask()
        log.info(f"land mask: {land_mask.sum()} land pixels of {land_mask.size}")
    except Exception as e:
        log.info(f"land mask unavailable (skipping overlay): {e}")
        land_mask = None

    # ── Eval-only ────────────────────────────────────────────
    if args.eval_only:
        if not args.ckpt_paths:
            raise SystemExit("--eval_only requires --ckpt_paths")
        model_specs = []
        for entry in args.ckpt_paths:
            parts = entry.split(':', 2)
            if len(parts) == 2:
                name, path = parts; label = name
            else:
                name, label, path = parts
            model_specs.append((name, label, path))

        loaded   = {}
        rmse_data = {}
        for name, label, path in model_specs:
            log.info(f"loading '{label}' from {path}")
            m = UNet(k_in=args.k_in, base_ch=args.base_ch, depth=args.depth).to(device)
            load_checkpoint(path, m); m.eval()
            loaded[name] = (label, m)
            rmse = evaluate_test_set(m, test_ds, device, n_steps=args.n_steps, log=log)
            rmse_data[label] = (rmse, np.zeros_like(rmse))
            np.savez(Path(log_dir) / f'eval_rollout_{name}.npz',
                     steps=np.arange(1, len(rmse) + 1),
                     rmse_mean=rmse, rmse_std=np.zeros_like(rmse))

        plot_rmse_comparison(rmse_data,
                             str(Path(log_dir) / 'eval_rmse_comparison.svg'))

        rollout_data = {}
        for name, (label, m) in loaded.items():
            pred, true, err = run_rollout_for_viz(
                m, test_ds, args.n_steps, device)
            rollout_data[label] = (pred, true, err)
        plot_comparison_2d(rollout_data,
                           str(Path(log_dir) / 'eval_compare_snapshots.svg'),
                           snap_start=args.snap_start,
                           n_snaps=args.n_snaps,
                           cmap=args.cmap,
                           land_mask=land_mask)

        for label, (mu, _) in rmse_data.items():
            log.info(f"  {label}: final RMSE={mu[-1]:.6f}  mean RMSE={mu.mean():.6f}")
        return

    # ── Train ───────────────────────────────────────────────
    if args.train:
        train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                                  num_workers=args.num_workers, pin_memory=True)
        val_loader   = DataLoader(val_ds,   batch_size=args.batch, shuffle=False,
                                  num_workers=args.num_workers, pin_memory=True)

        model = UNet(k_in=args.k_in, base_ch=args.base_ch, depth=args.depth)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        log.info(f"unet parameters: {n_params:,}")

        ckpt_path = Path(ckpt_dir) / 'best.pth'
        log.info(f"training "
                 f"({'commutativity reg' if args.comm_reg else 'baseline'})")
        trainer = Trainer(model, device, log,
                          lr=args.lr, wd=args.wd, epochs=args.epochs,
                          apply_comm_reg=args.comm_reg,
                          comm_weight=args.comm_weight,
                          norm_weight=args.norm_weight)
        history = trainer.fit(train_loader, val_loader,
                              epochs=args.epochs, ckpt_path=ckpt_path)
        plot_training(history, str(Path(log_dir) / 'sst_training.png'))

    # ── Eval after training ─────────────────────────────────
    if args.eval:
        ckpt_path = Path(ckpt_dir) / 'best.pth'
        log.info(f"loading checkpoint: {ckpt_path}")
        model = UNet(k_in=args.k_in, base_ch=args.base_ch, depth=args.depth)
        load_checkpoint(str(ckpt_path), model); model.to(device)
        rmse = evaluate_test_set(model, test_ds, device,
                                 n_steps=args.n_steps, log=log)
        plot_rmse_curve(rmse, str(Path(log_dir) / 'sst_rmse.png'))
        np.savez(Path(log_dir) / 'eval_rollout.npz',
                 steps=np.arange(1, len(rmse) + 1), rmse_mean=rmse)


if __name__ == '__main__':
    main()
