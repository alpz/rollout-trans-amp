# Controlling Transient Amplification Improves Long-horizon Rollouts

**Adeel Pervez, Francesco Locatello**

**NeurIPS 2026**

Code release for experiments in the paper:

| experiment | equation / data                              | directory |
|------------|----------------------------------------------|-----------|
| KdV        | 1-D Korteweg–de Vries  (synthetic)           | `kdv/`    |
| BVE        | 2-D Barotropic Vorticity Equation (synthetic) | `bve/`   |
| SST        | NOAA OISST weekly sea-surface temperature    | `sst/`    |

Each experiment trains an autoregressive UNet rollout model with an optional
JVP-based commutativity regularizer on the latent advance operator
`F = encode ∘ decode`.

The three subdirectories are independent: pick the experiment you care about
and run the scripts inside it. Each contains its own `train.py`,
`generate_data.py` (or `download_data.py` for SST), and a small
`utils.py` with logger / checkpoint helpers.

## Data

The KdV and BVE datasets used in the paper are on Hugging Face:
<https://huggingface.co/datasets/aligner222/rollout-trans-amp>

| file                   | contents                                         |
|------------------------|--------------------------------------------------|
| `kdv_dataset.npz`      | KdV train / val / test (256 / 120 / 120 trajectories) |
| `kdv_6soliton_ood.npz` | KdV out-of-distribution test set (5000 steps)    |
| `bve_dataset.h5`       | BVE vorticity trajectories with train / val / test split |

Download everything into `./data`:

```bash
pip install -U huggingface_hub
hf download aligner222/rollout-trans-amp --repo-type=dataset --local-dir data
```

The SST data is public NOAA data; see [SST](#sst--noaa-oisst-weekly) below.
The `generate_data.py` scripts can also regenerate the KdV and BVE data.

## Requirements

Python ≥ 3.9 with

```
numpy
scipy
torch >= 2.0      # needs torch.func.jvp / vjp
matplotlib
tqdm
h5py              # bve only
xarray            # sst only
netCDF4           # sst only, used by xarray to read the OISST .nc file
regionmask        # sst only, optional, used to overlay land mask on plots
```

A reasonable single command:

```bash
pip install numpy scipy "torch>=2.0" matplotlib tqdm h5py xarray netCDF4 regionmask
```

A CUDA-capable GPU is required

## Layout

```
.
  README.md
  kdv/
    train.py            # 1D UNet      + commutativity reg + eval
    fno_train.py        # 1D FNO       + commutativity reg + eval
    ufno_train.py       # 1D U-FNO     + commutativity reg + eval
    generate_data.py    # KdV pseudospectral data generator
    utils.py
  bve/
    train.py            # 2D UNet + commutativity reg + eval
    generate_data.py    # 2D BVE pseudospectral data generator
    utils.py
  sst/
    train.py            # full-field 2D UNet + commutativity reg + eval
    download_data.py    # NOAA OISST downloader
    sst_data.py         # NetCDF loader + padding to (192, 384)
    utils.py
```

All scripts log to `./logs/<run_id>/` and save checkpoints to
`./checkpoints/<run_id>/` by default, where `<run_id>` is an auto-incremented
integer per invocation. Both roots are configurable via `--log_root` and
`--ckpt_root`.

---

## KdV  (1-D)

### 1. Generate data

```bash
cd kdv
python generate_data.py --save_dir ./data \
                        --n_train 256 --n_val 64 --n_test 64 \
                        --n_timesteps 200 --t_max 100 \
                        --ic_type soliton
```

Output: `./data/kdv_dataset.npz` with keys `train`, `val`, `test`, `x`, `t`.
Defaults already produce 256 / 64 / 64 trajectories, so plain
`python generate_data.py` is equivalent.

### 2. Train (baseline)

```bash
python train.py --train --variant baseline \
                --data_path ./data/kdv_dataset.npz
```

### 3. Train (with commutativity regularization)

```bash
python train.py --train --variant commutativity \
                --data_path ./data/kdv_dataset.npz \
                --lambda_comm 1e-4 --comm_every 10
```

### 4. Compare two checkpoints

```bash
python train.py --eval_only \
                --data_path ./data/kdv_dataset.npz \
                --ckpt_paths baseline:./checkpoints/0/baseline/best.pth \
                             commutativity:./checkpoints/1/commutativity/best.pth
```

Saves per-step normalised MSE arrays and a rollout-comparison figure into the
new run's log directory.

### 5. FNO and U-FNO baselines

The same KdV dataset is used by two additional architectures with identical
CLI conventions. Each uses an `encode → decode → encode` (latent advance)
interface so the JVP commutativity regularizer drops in unchanged.

**FNO** (plain 1D Fourier Neural Operator):

```bash
python fno_train.py --train --variant baseline      --data_path ./data/kdv_dataset.npz
python fno_train.py --train --variant commutativity --data_path ./data/kdv_dataset.npz
python fno_train.py --eval_only --data_path ./data/kdv_dataset.npz \
                    --ckpt_paths baseline:./checkpoints/0/baseline/best.pth \
                                 commutativity:./checkpoints/1/commutativity/best.pth
```

Key knobs: `--modes`, `--width`, `--n_layers`, `--n_encoder_layers`
(controls the encode/decode split; default is `n_layers // 2`).

**U-FNO** (Wen et al. 2022, adapted to 1D; each U-FNO block adds a small
UNet path alongside the spectral convolution):

```bash
python ufno_train.py --train --variant baseline      --data_path ./data/kdv_dataset.npz
python ufno_train.py --train --variant commutativity --data_path ./data/kdv_dataset.npz
python ufno_train.py --eval_only --data_path ./data/kdv_dataset.npz \
                     --ckpt_paths baseline:./checkpoints/0/baseline/best.pth \
                                  commutativity:./checkpoints/1/commutativity/best.pth
```

Key knobs: `--modes`, `--width`, `--n_fno_layers`, `--n_ufno_layers`,
`--unet_depth`, `--n_encoder_layers` (default split is half of
`n_fno_layers + n_ufno_layers`).

---

## BVE  (2-D barotropic vorticity)

### 1. Generate data

```bash
cd bve
python generate_data.py --output ./data/bve_dataset.h5 \
                        --N 64 --n_traj 1000
```

The script writes vorticity trajectories of shape `(n_traj, n_saves, N, N)` to
HDF5, plus a `split` group with fixed train/val/test trajectory indices.

### 2. Train (baseline)

```bash
python train.py --train --eval \
                --h5_path ./data/bve_dataset.h5 --N 64
```

### 3. Train with commutativity regularization

```bash
python train.py --train --eval --comm_reg \
                --h5_path ./data/bve_dataset.h5 --N 64
```

### 4. Compare checkpoints

```bash
python train.py --eval_only --h5_path ./data/bve_dataset.h5 --N 64 \
                --ckpt_paths baseline:Baseline:./checkpoints/0/best.pth \
                             comm:Commutativity:./checkpoints/1/best.pth
```

The third entry of each `NAME:LABEL:PATH` triple is the display name shown in
plots; the second-arg form `NAME:PATH` (label = name) also works.

---

## SST  (NOAA OISST weekly)

### 1. Download data

```bash
cd sst
python download_data.py --dest ./data/sst.wkmean.1990-present.nc
```

This is the public NOAA OISST v2 weekly file (~200 MB). The padded field used
by the model is `(T, 192, 384)`: latitude reflect-padded by 6, longitude
wrap-padded by 12, so the depth-4 UNet bottleneck is `(12, 24)`.

### 2. Train (baseline)

```bash
python train.py --train --eval \
                --nc_path ./data/sst.wkmean.1990-present.nc
```

### 3. Train with commutativity regularization

```bash
python train.py --train --eval --comm_reg \
                --nc_path ./data/sst.wkmean.1990-present.nc
```

### 4. Compare checkpoints

```bash
python train.py --eval_only \
                --nc_path ./data/sst.wkmean.1990-present.nc \
                --ckpt_paths baseline:Baseline:./checkpoints/0/best.pth \
                             comm:Commutativity:./checkpoints/1/best.pth
```

---

## TODO

- [ ] Add FourCastNet experiment.
