"""Lightweight logging and checkpoint helpers."""

import logging
import os
import sys

import torch


def setup_logger(log_dir, name='main', log_file='log.txt', stdout=True):
    os.makedirs(log_dir, exist_ok=True)
    log = logging.getLogger(name)
    log.setLevel(logging.INFO)
    log.handlers.clear()

    if stdout:
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(ch)

    fh = logging.FileHandler(os.path.join(log_dir, log_file))
    fh.setFormatter(logging.Formatter("%(asctime)s - %(message)s"))
    log.addHandler(fh)
    return log


def create_run_dirs(log_root, ckpt_root):
    """Create a numbered run directory under both log_root and ckpt_root."""
    os.makedirs(log_root, exist_ok=True)
    os.makedirs(ckpt_root, exist_ok=True)
    for i in range(1000):
        log_dir = os.path.join(log_root, str(i))
        ckpt_dir = os.path.join(ckpt_root, str(i))
        if not os.path.isdir(log_dir):
            os.makedirs(log_dir)
            os.makedirs(ckpt_dir)
            return log_dir, ckpt_dir, i
    raise RuntimeError("Too many runs; clean up old directories.")


def save_checkpoint(model, optimizer, scheduler, epoch, loss, filepath):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'loss': loss,
    }, filepath)


def load_checkpoint(filepath, model, optimizer=None, scheduler=None, map_location=None):
    ckpt = torch.load(filepath, map_location=map_location)
    model.load_state_dict(ckpt['model_state_dict'])
    if optimizer is not None and 'optimizer_state_dict' in ckpt:
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
    if scheduler is not None and ckpt.get('scheduler_state_dict') is not None:
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
    return ckpt
