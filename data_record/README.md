# Data of "Recurrence-free quantum reservoir computing for time-series forecasting of chaotic dynamics from partial differential equations"

Authors: Adrien Venot Marco (Department of Aeronautics, Imperial College London), Osama Ahmed (Department of
Aeronautics, Imperial College London, and Qronon Ltd) and Luca Magri (Department of Aeronautics, Imperial College
London).

A convolutional autoencoder compresses solutions of the Kuramoto–Sivashinsky (KS) equation into a latent state of 6,
8, 10, 12 or 20 variables, a recurrence-free quantum reservoir computer (RF-QRC) forecasts the latent state, and the
decoder reconstructs the physical field. This record holds the data of the paper and the scripts that draw its
figures from them. The code that generates the data (KS solver, autoencoders, reservoirs, training, validation and
testing) is at <https://github.com/LukeMagher/cae-rfqrc>.

## Content

| File | Content | Extracted size |
|---|---|---|
| `README.md` | this description | |
| `cae_rfqrc_results.zip` | results behind every figure and table, result records of every numerical test, post-processing scripts | 633 data files, 71 MB |
| `cae_rfqrc_ks_dataset.zip` | KS solutions for training, validation and testing | 6 data files, 1.28 GB |
| `cae_rfqrc_readouts.zip` | trained readout matrices of every task | 1,104 data files, 0.84 GB |

The three archives extract into one folder, `cae-rfqrc-data/`. Each archive works on its own.

```
cae-rfqrc-data/
  README.md
  LICENSE
  postprocessing/                      figure script and the modules that it imports (results archive)
  data/
    MANIFEST.<archive>.json            size and SHA-256 of every data file of an archive
    analysis/                          intermediate results behind the figures
    cache/pipeline_data_5cd27cd0cc8c/  KS data and reference quantities
    experiments/paper_v2/              numerical tests A (factorial), B (training length), C (circuits), D (GHZ)
    experiments/scale_leak/            numerical test S (input scaling)
```

The folder names under `data/` are those that the code reads and writes. The name of the cache folder is a hash of
the configuration of the data.

## Redrawing the figures

Extract `cae_rfqrc_results.zip`. With Python 3.12 and the packages of `postprocessing/requirements.txt` (NumPy, SciPy,
pandas, Matplotlib, PyYAML),

```
python postprocessing/draw_figures.py
```

writes Figs. 4–14 of the paper and `NUMBERS.md`, which lists the numbers quoted with each figure and Tables S2 and S3
of the Supplemental Material, into `postprocessing/figures/`. The archive holds the expected `NUMBERS.md`. Nothing is
trained or decoded, and the code repository is not needed. The text of the figures is typeset with LaTeX if `latex` is
installed. The scripts in `postprocessing/` are copies of files of the code repository; `draw_figures.py` only sets
the data folder and executes `analysis/make_figures.py`.

## Using the record with the code

Extract the archives and set the environment variable `CAE_QESN_DATA` to the folder `cae-rfqrc-data/data`, or move
that folder to the root of the code repository. `python pack_data.py verify` checks every file against the manifests.
The `README.md` of the code explains how to regenerate each file.

## Conventions

- `L` is the latent dimension and `q` the number of qubits. One Lyapunov time (LT) is 82 time steps.
- Circuits: 110, 130 and 140 are C11, C13 and C14; 200 is the GHZ-prepared circuit, 201 the same circuit without
  state preparation and 202 with a random preparation; 3140, 3100, 3143, 3141, 3142 and 3144 are C14 with input
  scalings 0.25, 0.5, 1.25, 1.5, 2 and 2.5.
- A task is one reservoir: test, latent dimension, circuit, number of qubits and seed, e.g. `A_L10_c110_q10_s0`. In
  `experiments/scale_leak`, the label of the test in the task names and in the column `stage` is `A`.
- The dates of the calculations and the names of the machine and of the working copy are removed from the records.
  Everything else is as the code wrote it.

## Results archive

| Folder or file under `data/` | Content |
|---|---|
| `experiments/*/tasks/<task>/result.json` | 552 records, one per task (411 of tests A–D, 141 of test S): the task; one row for each leak rate and training length with the selected Tikhonov parameter, the valid prediction times (VPT) on validation and test, the long-term statistics and the Lyapunov exponents of the closed loop; the validation table; the timings; the software versions |
| `experiments/*/config.json` | configuration of the numerical tests as it was computed |
| `experiments/*/summary/stage_*.csv` | the rows of the result records as tables |
| `experiments/*/summary/gated/` | criteria of every readout (`readouts.csv`), tables by factor, and the report of tests A–D |
| `cache/…/meta.json`, `data_key.json`, `traj_means.json` | description of the KS data: parameters, seeds, numbers of steps, spatial mean, normalization |
| `cache/…/ks_les.npz`, `ks_les_fixed_mean.npz` | Lyapunov spectra of the KS equation, without and with a fixed spatial mean (the reference of the paper) |
| `cache/…/window_horizons_test.npz` | numerical horizon of every test window |
| `cache/…/latent*/lt_reference_v2.npz` | reference long-term statistics for each latent dimension |
| `analysis/` | intermediate results, one file or folder per figure (table below) |

| Fig. | Files under `data/` |
|---|---|
| 4 | `analysis/field_window.npz` |
| 5 | `analysis/cae_recon.json`, `analysis/latent_les/`, `cache/…/ks_les_fixed_mean.npz` |
| 6 | `experiments/paper_v2`: `tasks/*/result.json`, `summary/stage_A_val.csv`, `summary/gated/readouts.csv` |
| 7 | `analysis/feature_spectrum.npz`, `analysis/topk_directions/` |
| 8 | `analysis/input_scale_table.csv`, `analysis/l12_ridge_q12_s0.json` |
| 9 | `experiments/paper_v2` (test B), `cache/…/window_horizons_test.npz` |
| 10 | `analysis/longterm_stats.npz` |
| 11 | `experiments/paper_v2` (test A), `cache/…/latent*/lt_reference_v2.npz` |
| 12 | `experiments/paper_v2` (test A), `cache/…/ks_les_fixed_mean.npz` |
| 13 | `analysis/forecast_best.npz`; the numbers quoted with it: `analysis/forecast_best_windows.json`, `analysis/horizon_cap_*` |
| 14 | `analysis/shot_noise_vpt_capped.json` (from `analysis/shot_noise.json`) |

`analysis/shot_noise.json` keeps an earlier definition of the capped VPT in its entries `vpt_capped` and
`vpt_capped_mean`; the paper employs `analysis/shot_noise_vpt_capped.json`. In both files, `"shots": null` marks the
exact probabilities.

## Kuramoto–Sivashinsky dataset

Solutions of the KS equation on a periodic domain of length 22 with 512 grid points, stored every time step of 0.25,
after a transient of 1000 time units. Each file under `data/cache/pipeline_data_5cd27cd0cc8c/` is a NumPy array of
32-bit floats with axes (trajectory, time step, grid point):

| File | Shape | Use |
|---|---|---|
| `phys_train.npy` | (16, 21321, 512) | training: 10 LT of washout, 250 LT, one step |
| `phys_val.npy` | (12, 4100, 512) | validation: two windows per trajectory, 25 LT apart |
| `phys_test.npy` | (24, 9840, 512) | testing: three windows per trajectory, 40 LT apart |

`u = numpy.load("phys_test.npy", mmap_mode="r")` reads a file without loading it into memory. `meta.json` gives the
seeds, the spatial mean of the data (`frame_mean`) and the normalization of the errors (`sigma_u`).

## Readout archive

`data/experiments/*/tasks/<task>/readouts.npz` holds, for each of the 552 tasks, the trained readout matrices `W`
with axes (training length, leak rate, feature, latent variable) at the selected Tikhonov parameters (`lambdas`), the
leak rates (`leaks`), the numbers of training samples (`n_rows`) and the random parameters of the circuit (`alpha`).
`task.json` defines the task. The code repository is needed to compute the reservoir features to which the readouts
apply.

## Not in the record

The code regenerates the following files, which are not deposited: the KS data with the time step 0.25/16 (2.4 GB,
employed for Fig. 7b only; its results are in `analysis/topk_directions/`), the closed-loop long-term records
(1.0 GB), the validation and test records of every task, and the encoded data. The trained autoencoders are in the
code repository.

## Licence and citation

Copyright (C) 2026 Adrien Venot Marco, Osama Ahmed and Luca Magri.

The data and the scripts of this record are distributed under the terms of the GNU General Public License, version 3,
as published by the Free Software Foundation, as the code repository. Each archive holds the text of the licence in
`LICENSE`. The record is distributed without any warranty.

If you use these data, please cite the paper (reference to be added upon publication).
