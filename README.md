# Recurrence-free quantum reservoir computing for chaotic partial differential equations

Code of the paper *Recurrence-free quantum reservoir computing for time-series forecasting of chaotic dynamics from
partial differential equations*, by A. Venot Marco, O. Ahmed and L. Magri.

A convolutional autoencoder compresses solutions of the Kuramoto–Sivashinsky (KS) equation (domain length 22, 512 grid
points, time step 0.25) into a latent state of 6, 8, 10, 12 or 20 variables. A recurrence-free quantum reservoir
computer (RF-QRC) forecasts the latent state, and the decoder reconstructs the physical field. The repository contains
the pipeline that generates the data and trains, validates and tests the RF-QRCs; the trained autoencoders; the
scripts that draw every figure of the paper; and the TikZ sources of the schematics.

## Contents

```
pipeline/            experiment pipeline: KS data, encodings, references, training, validation, test, criteria
  configs/           paper.yaml (tests A, B, C, D), scale_leak.yaml (test S), fine.yaml (fine-dt data), smoke.yaml
QESN/QRC/            the RF-QRC: Qiskit circuits (unitary.py, archs.py), JAX statevector executor (fast_sim.py),
                     streamed ridge regression, closed loops and Lyapunov exponents (qrc_SGD_new.py)
CAE/neuralnetwork/   autoencoder (autoencoder2.py), batched encoding, Lyapunov exponents in the latent space
CAE/weights/         trained autoencoders, one per latent dimension
Kuramoto_Sivashinsky/  ETDRK4 solver of the KS equation
analysis/            make_figures.py (Figs. 4-14) and the scripts that compute its intermediate files
figures/             the generated figures, NUMBERS.md (numbers printed by make_figures.py) and NUMBERS_additional.md
schematics/          TikZ sources of Figs. 1-3 and 15
tests/               quick checks (about 1 minute)
pack_data.py         packs the archives of the data record and verifies an extracted data root
data_record/         README, launcher and requirements of the data record
```

Code paths keep the historical name QESN. In file names and tables, `L` is the latent dimension and `q` the number of
qubits.

## Installation

Python 3.12 with the versions in `requirements.txt` (full freeze in `requirements-freeze.txt`):

```bash
pip install -r requirements.txt
```

or `bash setup_env.sh` (conda; `CPU_ONLY=1 bash setup_env.sh` on a machine without GPU). Run everything from the
repository root, and check the installation with

```bash
python -m pytest tests -q
```

The tests adapt to the installed data (see "Data"). Without data, the checks of the stored results are skipped. With
the data record, the checks that need files that are not deposited are skipped. With a complete data root packed by
`python pack_data.py full`, every check is mandatory and a missing file is a failure. The tests recognize the data by
`MANIFEST.results.json` and `MANIFEST.full.json` in the data root, and they compare the data root with the manifest
(existence and size of every file); `python pack_data.py verify` also checks the SHA-256 of every file.

## Quantum circuits

The reservoirs are parametrized Qiskit circuits (`QESN/QRC/unitary.py`). `reservoir_circuit(dim, qubits, config)`
returns a `qiskit.QuantumCircuit` in which every rotation angle is one entry of the parameter vector `theta`, and
`reservoir_angles(u, alpha, ...)` gives the values of `theta` for the latent input `u` and the fixed random parameters
`alpha`. Training needs the probabilities of millions of inputs, and the Lyapunov exponents need their derivatives
with respect to the input. Therefore, the gate list of the Qiskit circuit is executed by an exact statevector executor
written in JAX (`QESN/QRC/fast_sim.py`, double precision), which can be compiled, vectorized and differentiated.
`tests/test_quick.py` checks the executor against `qiskit.quantum_info.Statevector` and the Qiskit Aer statevector
simulator. Qubit 0 is the most significant bit of the basis-state index (Qiskit's order is the reverse;
`unitary.qiskit_probs` converts).

The runs of the paper were made with the same circuits written in PennyLane 0.45.1. On the same machine, the Qiskit
implementation gives probabilities and input derivatives that are bit-for-bit identical to the PennyLane
implementation for every circuit of the paper (C11, C13, C14, the GHZ-prepared circuit and its two variants, and the
input-scaled C14), with 6, 8, 10, 11, 12 and 13 qubits and 6, 8, 10, 12 and 20 latent variables, on the three inputs
that we compared for each combination.

Circuit identifiers (`QESN/QRC/archs.py`): 110, 130 and 140 are C11, C13 and C14; 200 is the GHZ-prepared circuit,
201 the same circuit without state preparation and 202 with a random preparation; 3140, 3100, 3143, 3141, 3142 and
3144 are C14 with input scalings 0.25, 0.5, 1.25, 1.5, 2 and 2.5 (140 has scaling 1).

## Autoencoders

`CAE/weights/` contains the five trained autoencoders used in the paper, one per latent dimension (6, 8, 10, 12 and
20). The original training script is not part of this repository, and the exact training trajectories and the
original random seeds are not available, so the training cannot be reproduced exactly. Reproduction therefore starts
from the supplied weights: every result of the paper is computed from them. The autoencoders were trained at different times, on different trajectories of the KS
equation. In the pipeline, seed 1 only defines the reference mean of the data (`pipeline/README.md`, "Data"); it does
not identify the trajectories with which the autoencoders were trained.

## Data

All data live in one folder, the *data root*: `data/` in the repository root, or any folder named by the environment
variable `CAE_QESN_DATA`. The code reads from and writes to the data root only; git tracks nothing in it.

```
data/
  cache/pipeline_data_5cd27cd0cc8c/   paper data (1.4 GB): KS trajectories of every split, encodings,
                                      reference Lyapunov spectra and long-term statistics, numerical horizons
  cache/pipeline_data_a5c928fc360c/   fine-dt data (2.4 GB), used only by analysis/topk_directions.py (Fig. 7b)
  experiments/paper_v2/               tests A (factorial), B (training length), C (circuits) and D (GHZ ablation)
  experiments/scale_leak/             test S (input scaling)
  analysis/                           intermediate files of the analysis scripts
```

The names of the cache folders are hashes of the data configuration, and each experiment folder holds a frozen copy of
its configuration; the configurations in `pipeline/configs/` reproduce both (checked by the tests).

The data are deposited in one record on Zenodo, <https://doi.org/10.5281/zenodo.25668191>. Its `README.md` describes
every file.

| File of the record | Extracted size | Content |
|---|---|---|
| `cae_rfqrc_results.zip` | 633 data files, 71 MB | every input of `analysis/make_figures.py`, the result records and summary tables of tests A–D and S, and a copy of the figure script with the modules that it imports (`postprocessing/`) |
| `cae_rfqrc_ks_dataset.zip` | 6 data files, 1.28 GB | KS solutions for training, validation and testing |
| `cae_rfqrc_readouts.zip` | 1,104 data files, 0.84 GB | trained readout matrices of every task |

The archives extract into `cae-rfqrc-data/`. Set `CAE_QESN_DATA` to `cae-rfqrc-data/data`, or move that folder to the
repository root, and check the extracted files:

```bash
python pack_data.py verify                  # checks every file against the manifests of the archives
```

Each archive carries a manifest, `data/MANIFEST.<archive>.json`, which lists the size and the SHA-256 of every data
file. The archives are made from a data root with `python pack_data.py results`, `dataset` and `readouts`; the files of
the record that are not data are in `data_record/`. The record is distributed under the same licence as this code.

The record holds the scientific content of the authors' data root. The other files of the data root are regenerated
by the pipeline and the analysis scripts: the fine-dt data, the encodings, the closed-loop long-term records and the
validation and test records of every task. Run logs and console outputs are left out. The records of the computing
environment keep the versions of Python and of the libraries, without the name of the machine, the revision of the
working copy and the dates of the calculations.

## Figures

```bash
python analysis/make_figures.py                   # Figs. 4-14 -> figures/fig04_... fig14_... and figures/NUMBERS.md
python analysis/make_figures.py latent factorial  # a subset; writes figures/NUMBERS_<names>.md, never NUMBERS.md
```

The script reads stored results; nothing is trained. Subset names: `field latent factorial variance mechanism
bandwidth training longterm floors dynamics best sampling tables`. Text in the figures is typeset with LaTeX when
`latex` is installed, as in the paper; otherwise, or with `CAE_QESN_USETEX=0`, matplotlib's Computer Modern fonts are
used. `figures/NUMBERS_additional.md` lists numbers of the paper that `make_figures.py` does not print (common clock
of the valid prediction time, finite sampling, windows of Fig. 13). The figure files carry no optional PDF metadata
(creation date, creator, producer).

| Fig. | Function | Data | Produced by |
|---|---|---|---|
| 4 | `field` | `analysis/field_window.npz` | `analysis/field_window.py` |
| 5 | `latent` | `analysis/cae_recon.json`, `analysis/latent_les/`, cache `ks_les_fixed_mean.npz` | `analysis/cae_recon.py`, `analysis/latent_lyapunov_exact.py --L <L>` |
| 6 | `factorial` | `experiments/paper_v2`: `tasks/*/result.json`, `summary/stage_A_val.csv`, `summary/gated/readouts.csv` | `pipeline run --stage A`, `pipeline gated` |
| 7 | `mechanism` | `analysis/feature_spectrum.npz`, `analysis/topk_directions/` | `analysis/feature_spectrum.py`, `analysis/topk_directions.py c140q10 / c140q12 / leg5` |
| 8 | `bandwidth` | `analysis/input_scale_table.csv`, `analysis/l12_ridge_q12_s0.json` | `analysis/input_scale_table.py`, `analysis/l12_ridge_stability.py` |
| 9 | `training` | test B; cache `window_horizons_test.npz` | `pipeline run --stage B` |
| 10 | `longterm` | `analysis/longterm_stats.npz` | `analysis/longterm_stats.py` (from `pipeline longterm`) |
| 11 | `floors` | test A; cache `latent*/lt_reference_v2.npz` | `pipeline gated`, `pipeline prepare` |
| 12 | `dynamics` | test A; cache `ks_les_fixed_mean.npz` | `pipeline gated`, `pipeline prepare` |
| 13 | `best` | `analysis/forecast_best.npz`; test B | `analysis/forecast_best.py` |
| 14 | `sampling` | `analysis/shot_noise_vpt_capped.json` | `analysis/shot_noise.py`, `analysis/shot_noise_summary.py` |

`analysis/common.py` holds the data paths, the loaders of the results and the plot style. The selection has two steps.
First, the pipeline selects the Tikhonov parameter for each leak rate on the validation data; in test S, this step
contains the stability screen and its fallback (`pipeline/README.md`). `rows` returns the resulting readouts, one for
each task, leak rate and training length, with their criteria. Second, `selected` returns, for each configuration and
seed, the readout with the largest mean validation VPT among all the leak rates. The readouts that are flagged by the
screen (`screen_failed`) are not skipped in this step.

**Schematics (Figs. 1–3 and 15).** `schematics/pipeline.tex` (Fig. 1), `qrc_loop.tex` (Fig. 2), `circuits.tex`
(Fig. 3) and `protocol.tex` (Fig. 15) are standalone TikZ files that share the preamble `schematic_style.tex`. Compile
each in that folder with `pdflatex <name>.tex`.

### Intermediate files

| Script | Output in `data/analysis/` | Time (RTX 2070, 12 threads) |
|---|---|---|
| `field_window.py` | `field_window.npz` | 3 s |
| `cae_recon.py` | `cae_recon.json` | 5 s |
| `input_scale_table.py` | `input_scale_table.csv` | 1 s |
| `longterm_stats.py` | `longterm_stats.npz` | 20 s |
| `forecast_best.py` | `forecast_best.npz` | 20 s |
| `feature_spectrum.py` | `feature_spectrum.npz` | 75 s |
| `latent_lyapunov_exact.py --L {6,8,10,12,20}` | `latent_les/` | 2–10 min per `L` |
| `topk_directions.py {c140q10,c140q12,leg5}` | `topk_directions/` | 4 / 20 / 1 min |
| `l12_ridge_stability.py` | `l12_ridge_q12_s0.json` | 35 min |
| `shot_noise.py --shots 1e3 1e4 1e5 1e6 1e7 inf --seed 0` | `shot_noise.json` | |
| `shot_noise_summary.py` | `shot_noise_vpt_capped.json` | |
| `horizon_cap.py` | `horizon_cap_*.csv`, `horizon_cap_summary.json` | |
| `forecast_best_windows.py` | `forecast_best_windows.json` | 1.5 min |

A regenerated intermediate file can differ in size from the archived file. The manifest check of the tests then
reports the difference; extract the archive again to restore the archived files.

`forecast_best.py`, `forecast_best_windows.py` and `shot_noise.py` re-run the stored readout of Fig. 13
(`B_L10_c140_q13_s3`, 4000 LT of training data); no reservoir is retrained. The valid prediction time and the
numerical horizon are both counted from the first prediction (`analysis/horizon_cap.py`). `shot_noise.json` is the
exception: its entries `vpt_capped` and `vpt_capped_mean` keep the historical cap, the minimum of the valid prediction
time and the horizon without the common clock, which gives a mean of 5.3853 LT for exact probabilities.
`shot_noise_summary.py` applies the common clock to this file and writes `shot_noise_vpt_capped.json`, with a mean of
5.3816 LT for exact probabilities. The paper and Fig. 14 employ the values of `shot_noise_vpt_capped.json`.

## Re-running the experiments

```bash
python -m pipeline prepare  --config pipeline/configs/paper.yaml       # data, encodings, references (~40 min)
pipeline/run_local.sh pipeline/configs/paper.yaml A                    # test A (~45 h on one RTX 2070)
python -m pipeline run      --config pipeline/configs/paper.yaml --stage B
python -m pipeline circuits --config pipeline/configs/paper.yaml       # test C
python -m pipeline run      --config pipeline/configs/paper.yaml --stage D
python -m pipeline longterm --config pipeline/configs/paper.yaml --stage all
python -m pipeline gated    --config pipeline/configs/paper.yaml
TEST_S='(circuit in (140, 3100, 3140, 3141) and q in (10, 12)) or (q == 13 and circuit == 140 and L in (8, 10, 12)) or (q == 13 and circuit in (3100, 3141) and (L == 12 or (L in (8, 10) and seed < 2))) or (circuit in (3142, 3143, 3144) and L == 12 and q in (12, 13))'
python -m pipeline list     --config pipeline/configs/scale_leak.yaml --stage A --only "$TEST_S"   # must print "137 tasks"
python -m pipeline run      --config pipeline/configs/scale_leak.yaml --stage A --only "${TEST_S:?set TEST_S first}"
python -m pipeline prepare  --config pipeline/configs/fine.yaml
```

Finished tasks are never recomputed: with a complete data root in place, these commands only check or complete the
stored experiments. To recompute from scratch, set `CAE_QESN_DATA` to an empty folder. `pipeline/README.md` describes
the protocol (data splits, Galilean frame, selection on validation, criteria, outputs).

`pipeline/run_local.sh` restarts a failed run up to `MAX_RESTARTS` times (default 20). If no run succeeds, it exits
with the status of the last failed run, after printing the status of the stage. `python -m pipeline run` exits with a
non-zero status if a task or the gated report fails (`--no-gated` skips the report), and `python -m pipeline longterm`
exits with a non-zero status if a re-run fails.

**Test S must be run with the filter `TEST_S`.** The grid of `scale_leak.yaml` expands to 360 tasks, among which are
Legendre controls with up to 888,030 features, whose Gram matrices would need about 31.5 TB. `TEST_S` selects the 137
quantum configurations of the paper. The archive also holds four classical Legendre controls (`A_L10_c3205_q10_s0`,
`A_L10_c3206_q10_s0`, `A_L8_c3206_q10_s0`, `A_L8_c3207_q10_s0`), which the paper does not report.

**Reproducibility.** Every random quantity is seeded from the configuration. We distinguish the equivalence of the
two implementations of the circuits from the reproducibility of the whole pipeline on another platform.

*Equivalence of the circuits.* The archived results were computed with circuits defined in PennyLane, and this
repository defines the same circuits in Qiskit. On the same machine, the two implementations give bit-for-bit
identical probabilities and input derivatives for the circuits, the sizes and the inputs compared in "Quantum
circuits". This statement concerns the circuits only.

*Reproducibility of the pipeline.* The archived results were computed with the batched work (training and washouts) on
a CUDA GPU and the closed loops on a CPU (`device` and `seq_device` in each `result.json`; software versions in
`data/experiments/paper_v2/config.json`). We repeated the tasks of tests A, D and S with up to 10 qubits on a CPU with
the code of this repository. In tests A and D, 1,137 of the 1,221 matched readouts had identical test valid prediction
times, and the maximum difference was 0.022 Lyapunov times. Among the matched readouts of test S, the maximum
difference was 0.15 Lyapunov times. Some readouts of test S could not be paired, because validation selected a
neighbouring Tikhonov parameter. Long-term estimates (Lyapunov exponents, Kaplan–Yorke dimension, long-term statistics
and the criteria based on them) can depend on the computational platform, because the closed-loop forecasts are
chaotic. The KS reference spectrum can also differ: a recomputation of the fixed-mean reference on macOS arm64 gave a
leading exponent of 0.04819, against 0.04857 stored. The percentages in the paper refer to the stored reference,
`cache/pipeline_data_5cd27cd0cc8c/ks_les_fixed_mean.npz`, which is part of the data record.

## Authors

The authors of this repository are the authors of the paper: Adrien Venot Marco (Department of Aeronautics, Imperial
College London), Osama Ahmed (Department of Aeronautics, Imperial College London, and Qronon Ltd) and Luca Magri
(Department of Aeronautics, Imperial College London).

## Licence

Copyright (C) 2026 Adrien Venot Marco, Osama Ahmed and Luca Magri.

This code is free software: you can redistribute it and modify it under the terms of the GNU General Public License,
version 3, as published by the Free Software Foundation (see `LICENSE`). It is distributed without any warranty.

## Citation

If you use this code, please cite the paper (reference to be added upon publication).
