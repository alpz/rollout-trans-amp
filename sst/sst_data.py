"""
SST full-field dataset
======================
Loads the NOAA OISST weekly NetCDF (T, 180, 360) and pads it to (T, 192, 384)
so that the full global field can be fed directly to a depth-4 UNet.

  Latitude  180 → 192 : reflect (mirror at poles)
  Longitude 360 → 384 : wrap    (periodic at 0°/360°)

Each dataset sample is a sliding window through time:

    (x, y, xn, yn)
    x  : (k_in, 192, 384)  consecutive input frames
    y  : (1,    192, 384)  next frame (target)
    xn : (k_in, 192, 384)  random-time input frames
    yn : (1,    192, 384)  frame following xn
"""

import numpy as np
import torch
import xarray as xr
from pathlib import Path
from torch.utils.data import Dataset


PAD_H = 192
PAD_W = 384
LAT_PAD = 6
LON_PAD = 12


def _pad_field(sst: np.ndarray) -> np.ndarray:
    """Pad (T, 180, 360) → (T, 192, 384). Reflect lat, wrap lon."""
    padded = np.pad(sst,
                    pad_width=((0, 0), (LAT_PAD, LAT_PAD), (0, 0)),
                    mode='reflect')
    padded = np.pad(padded,
                    pad_width=((0, 0), (0, 0), (LON_PAD, LON_PAD)),
                    mode='wrap')
    return padded.astype(np.float32)


def get_land_mask() -> np.ndarray:
    """Return a (192, 384) boolean land mask via Natural Earth polygons.
    Requires the optional `regionmask` package; if it's missing or fails,
    the training script falls back to no mask overlay."""
    import regionmask

    lats = np.linspace(-89.5,  89.5, 180)
    lons = np.linspace(-179.5, 179.5, 360)
    land_region = regionmask.defined_regions.natural_earth_v5_0_0.land_110
    mask = land_region.mask(lons, lats)
    land_2d = ~np.isnan(mask.values)

    land = np.pad(land_2d[np.newaxis],
                  pad_width=((0, 0), (LAT_PAD, LAT_PAD), (0, 0)),
                  mode='reflect')[0]
    land = np.pad(land[np.newaxis],
                  pad_width=((0, 0), (0, 0), (LON_PAD, LON_PAD)),
                  mode='wrap')[0]
    return land.astype(bool)


def load_sst_full_field(nc_path: str, n_train=1400, n_val=150, logger=None):
    """Read the NetCDF, pad to (T, 192, 384), and split chronologically into
    train / val / test."""
    nc_path = str(Path(nc_path).expanduser())

    def _log(msg):
        (logger.info if logger is not None else print)(msg)

    _log(f"loading SST from {nc_path}")
    ds  = xr.open_dataset(nc_path)
    sst = ds['sst'].values.astype(np.float32)
    ds.close()

    sst = np.nan_to_num(sst, nan=0.0)
    T_total = sst.shape[0]
    n_test  = T_total - n_train - n_val
    if n_test <= 0:
        raise ValueError(
            f"not enough timesteps: T={T_total}, n_train={n_train}, n_val={n_val}")

    _log(f"split | train: {n_train}  val: {n_val}  test: {n_test} weeks")
    train = _pad_field(sst[:n_train])
    val   = _pad_field(sst[n_train : n_train + n_val])
    test  = _pad_field(sst[n_train + n_val :])
    return train, val, test


class SSTFullFieldDataset(Dataset):
    """Sliding-window dataset over the global SST field."""
    def __init__(self, data: np.ndarray, k_in: int,
                 mean: float = None, std: float = None):
        self.k_in = k_in
        self.data = data.astype(np.float32)
        self.mean = float(self.data.mean()) if mean is None else mean
        self.std  = float(self.data.std())  if std  is None else std
        self.data = (self.data - self.mean) / (self.std + 1e-8)
        self.T = self.data.shape[0]
        self.indices = list(range(self.T - k_in))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        t  = self.indices[idx]
        x  = self.data[t          : t + self.k_in]
        y  = self.data[t + self.k_in : t + self.k_in + 1]
        tp = np.random.randint(0, self.T - self.k_in)
        xn = self.data[tp          : tp + self.k_in]
        yn = self.data[tp + self.k_in : tp + self.k_in + 1]
        return (torch.from_numpy(x),  torch.from_numpy(y),
                torch.from_numpy(xn), torch.from_numpy(yn))


def load_datasets(nc_path, k_in, n_train=1400, n_val=150, logger=None):
    train_data, val_data, test_data = load_sst_full_field(
        nc_path, n_train=n_train, n_val=n_val, logger=logger)

    train_ds = SSTFullFieldDataset(train_data, k_in)
    val_ds   = SSTFullFieldDataset(val_data,   k_in,
                                   mean=train_ds.mean, std=train_ds.std)
    test_ds  = SSTFullFieldDataset(test_data,  k_in,
                                   mean=train_ds.mean, std=train_ds.std)

    def _log(msg):
        (logger.info if logger is not None else print)(msg)
    _log(f"samples | train: {len(train_ds)}  val: {len(val_ds)}  "
         f"test: {len(test_ds)}")
    return train_ds, val_ds, test_ds
