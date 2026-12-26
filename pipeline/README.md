# Paper-results pipeline (CAE-QESN on Kuramoto–Sivashinsky)

Generates KS data, trains and evaluates statevector QESNs over a factorial grid, and writes
statistically analysable results. Every random quantity is seeded from the config and the
checkpoints are resumable. It uses the streamed multi-leak / multi-λ / multi-length ridge training
and the fast statevector executor of `QESN/QRC/`. All outputs go under the data root
(`data/` by default, or `$CAE_QESN_DATA`): `cache/` for data and references, `experiments/<name>/`
for results.

```
python -m pipeline prepare  --config pipeline/configs/paper.yaml   # data, encodings, references (once, ~40 min)
python -m pipeline estimate --config pipeline/configs/paper.yaml   # measured runtime prediction
pipeline/run_local.sh pipeline/configs/paper.yaml A                # stage A to completion (restarts on crash)
python -m pipeline run      --config pipeline/configs/paper.yaml --stage B
python -m pipeline run      --config pipeline/configs/paper.yaml --stage D   # metrology (GHZ) ablation
python -m pipeline circuits --config pipeline/configs/paper.yaml   # stage C
python -m pipeline longterm --config pipeline/configs/paper.yaml --stage all   # long-term re-runs (derived/lt)
python -m pipeline gated    --config pipeline/configs/paper.yaml   # gated report (summary/gated)
python -m pipeline status   --config pipeline/configs/paper.yaml --stage A
```
`run` ends with the gated report. Lock files let several processes share one experiment
(`--shard i/n`). Configs: `configs/paper.yaml` (experiments A, B, D), `configs/scale_leak.yaml`
(input scale), `configs/fine.yaml` (fine-dt data), `configs/smoke.yaml` (toy sizes, every code path),
`tests/tiny.yaml` (smallest end-to-end run).

## Data (`data.py`)
- **Independent trajectories.** Every trajectory starts from its own random initial condition. A
  1000-time-unit transient (≈48 LT) is discarded. Seeds come from `data.master_seed`, with a
  separate stream per split, so the training, validation and test trajectories of the reservoir
  are independent.
- **Seed 1 and the autoencoders.** We reserve seed 1 to define the reference mean (next item). The
  reservoir training, validation and test trajectories have separate seeds, from which seed 1 is
  excluded. The autoencoder training seeds are unknown.
- **Galilean frame (`data.frame`, `pipeline/galilean.py`).** KS conserves the spatial mean c of u
  and is Galilean invariant: a solution with mean c is the zero-mean dynamics carried along at speed
  c. A random initial condition has its own mean (std ≈ 0.044), so in a fixed frame its patterns
  drift at their own speed, and trajectories with different means drift relative to each other.

  The pipeline therefore keeps natural random initial conditions (`ic_mean: null`) and maps every
  trajectory exactly to one frame, `u_ref(x,t) = u(x + (c − c_ref)t, t) − c + c_ref`. The reference
  mean, c_ref = −0.040842, is a convention: it is the spatial mean of the initial condition of
  seed 1, i.e. the mean of the 512 standard normal draws of NumPy's `default_rng(1)`. The keyword
  `cae` of `data.frame` and `data.ic_mean`, which selects this mean, is a historical name. The shift
  is a Fourier phase, so there is no interpolation error. Because c is conserved, it can be measured
  from any one snapshot.
  - **Deployment** works for any initial condition: measure c, transform, encode, forecast,
    decode, apply the inverse transform.
  - **Errors are frame invariant** (isometry), so VPTs are physical-frame VPTs.
  - **Exactness.** The transform is exact for the PDE. The discrete ETDRK4 solution is equivariant
    up to the solver's own truncation error.
- **Splits (paper config).**
  - Train: 16 × 250 LT, each with a 10 LT washout. Stage A uses the first 8 (2000 LT); stage B
    nests 250 to 4000 LT.
  - Validation: 12 trajectories × 2 windows = 24 forecasts of up to 10 LT.
  - Test: 24 trajectories × 3 windows = 72 forecasts of up to 20 LT. The same 24 × 120 LT also
    give the long-term reference statistics.
- **Normalisations are fitted on the training split only:** the CAE input `maxnorm` (max |u|) and
  the latent min–max scaling to [0, 1].
- **Batched integration.** All trajectories are integrated as one batch. `tests/test_quick.py`
  compares one trajectory of a batch with its individual integration.
- **Cache.** Physical data (float32 memmaps) and per-CAE encodings are stored in
  `cache/pipeline_data_<hash of ks+data>/`. Each file is written to a temporary name and renamed
  when complete.

## Training (`QRC.qrc_SGD_new.train_segments`)
One pass of circuit evaluations per task covers every leak rate, every λ and every nested training
length. The reservoir is recurrence-free, so p(u_t) is shared, and the ridge parameter only enters
the solve. Each training trajectory starts from the zero reservoir state, x = 0, before its own
washout, and training continues from the state at the end of the washout (the washout rows are not
fitted). Ridge:
`(G + β I) W = B` with **β = λ · tr(G)/2^q** (`model.beta_mode: trace`), i.e. relative to the mean
eigenvalue of G. One λ grid (1e-13 … 1e-1) therefore means the same thing across q, leak rates and
training lengths. The training pass also records the participation ratio (effective dimension) of
the reservoir features.

## Validation, then test (`evaluation.py`, `runner.py`)
1. **Validate every readout:** (length, leak, λ) on the 24 validation windows (closed-loop VPT,
   latent NRMSE > 0.5). Closed loops run in 1-LT chunks and stop when the VPT is known, so the cost
   is about the VPT, not the horizon. The teacher-forced one-step error is also recorded.
2. **Select λ per (length, leak)** by mean validation VPT; ties go to the larger λ. Selections at
   the edge of the λ grid are flagged (`lambda_at_edge`).
   - **Stability screen (test S only).** The screen (`evaluation.stability_screen`) is on in
     `configs/scale_leak.yaml` and off in `configs/paper.yaml`. Within each leak rate, the three λ
     with the largest validation VPT are screened in that order. For each of them, two closed loops
     of 40 LT start from the first validation windows of two trajectories, and their first 5 LT are
     discarded. The first λ whose two closed loops remain finite and on the attractor
     (`metrics.run_is_stable`, with the latent statistics of the validation data as the reference)
     is retained. If none passes, the λ with the largest validation VPT is retained and the readout
     is flagged (`screen_failed`).
3. **Test only the selected readouts** (one per training length and leak rate) on the 72 test
   windows:
   - **VPT:** latent, decoded (vs decoded truth) and physical (vs the true KS field). Forecasts
     run 3 LT past the latent VPT; a VPT that is never crossed is flagged as censored.
   - **Long-term statistics:** 4 closed loops × 120 LT (first 10 LT discarded), started on
     different test trajectories. Compared with the true test pool via:
     - latent W1 per dimension / std
     - W1 of the u-PDF and of the energy PDF
     - error of the energy spectrum
     - Hellinger distance of the joint PDF of the spatial derivatives (u_x, u_xx), on a histogram
       of 40 × 40 bins (`metrics.joint_edges`, `metrics.physical_compare2`)
     - std ratio (detects collapse to a fixed point)

     Each metric has a **sampling floor** (the same metric between true data of the same size and
     the pool) and a **CAE floor** (decoded true latents vs true fields), stored with the references.
   - **Lyapunov spectrum:** 6000 steps after 400 burn-in steps, in blocks of 200 steps (see below).
4. **Select the leak rate** (tests A and S; `selected` in `analysis/common.py`, and
   `analysis/input_scale_table.py` for test S): for each latent dimension, circuit, number of
   qubits and seed, the leak rate with the largest mean validation VPT among all the leak rates. In
   test S, the readouts flagged by the screen take part in this selection.
5. **Selection never uses test data.** Stage B picks its configurations by validation VPT; the
   analysis headline uses validation only.

### Lyapunov exponents as distributions (`lyapunov.py`)
A finite-time LE estimate keeps fluctuating after its running mean has plateaued. A reference run
keeps every reorthonormalisation step. Summing those steps over windows as long as the QESN run
(6000 steps, i.e. 1500 time units, i.e. 75 reference steps of 20 time units) gives the reference
distribution of the estimator at that horizon. For every QESN exponent the pipeline reports:
- its percentile in that distribution, and `in_band` if it lies inside the central 95%;
- a z-score using batch-means standard errors of both runs;
- relative errors.

The Kaplan–Yorke dimension gets the same percentile treatment. `le1_chaotic` flags readouts whose
closed loop is not chaotic.

Three calculations must be distinguished:
- **KS equation with fixed mean (dynamics criterion).** `references.ks_lyapunov_reference_fixed_mean`
  propagates zero-mean tangent vectors of the physical KS equation for 2000 × 20 time units
  (`references.ks_les`), which gives 26 complete windows of 1500 time units. The dynamics criterion
  of `gated.py` requires the leading exponent and the Kaplan–Yorke dimension of the QESN to lie
  between the 2.5th and the 97.5th percentiles of these 26 windows (columns `fm_*` of
  `summary/gated/readouts.csv`).
- **Auxiliary latent reference.** `LatentData.latent_lyapunov_reference` (Benettin via the CAE,
  finite differences in single precision, `CAE/neuralnetwork/latent_lyapunov.py`) runs for
  8000 × 20 time units (`references.latent_les`), which gives 106 windows. The test stage compares
  every readout with it (columns `le*` and `ky_*` of the result rows). The criteria do not use this
  reference.
- **Algorithm 1 of the paper (latent Lyapunov exponents).** `analysis/latent_lyapunov_exact.py`
  computes the exponents of the latent dynamics with Jacobian–vector products in double precision,
  over 1000 intervals of 20 time units after 2000 time units (Fig. 5b of the paper and Table S2 of its
  Supplemental Material).

## Reservoirs
- **C11, C13, C14** (`110`, `130`, `140`): Sim et al. ansatzes after the fully entangling angle
  encoding. Fixed random angles α ~ U(0, 4π).
- **Metrology reservoir** (`200`, `QRC/unitary.py`): the design of Connerty, LaBorde & Evans,
  *Leveraging metrologically useful states in quantum reservoir networks*, arXiv:2607.06500.
  - **State preparation:** a GHZ state (H plus a CNOT cascade).
  - **Re-uploading blocks** (n_c = 3), each made of:
    - Euler rotations Rz·Rx·Rz on every qubit, with angles affine in the input
      (Θ = x·W_in + W_bias);
    - input-dependent CRY/CRX gates within qubit pairs;
    - an adjacent CRZ cascade.
  - **Initialisation:** the paper's (input weights within π/(d·n_c)).
  - **Adapted to our approach:** recurrence-free (the circuit acts on |0…0⟩ at every step; memory
    comes from the leaky average), with all 2^q probabilities read out exactly. There are no
    memory/readout qubits, mid-circuit measurements or shots.
  - The paper's figure leaves the order of the pair gates ambiguous; R–CRY–R–CRX–R is used.
- **Ablations** (stage D): `201` is the same blocks from |0…0⟩ (no GHZ), and `202` is a fixed
  random low-depth preparation (2 brickwork layers) instead of GHZ. 200, 201 and 202 share the
  block weights of a seed, so the comparison is paired.
- **Input scale:** latent inputs are mapped to [0, 1] rad (`model.input_scale`). The input-scale
  experiment uses the C14 variants 3100 and 3140–3144 of `QRC/archs.py`, which encode s·u.
- **Classical control:** Legendre polynomial features of total degree ≤ n (ids 3201–3209,
  `QRC/archs.py`), run through the same pipeline.

## Grid (stage A) and what it can answer
L ∈ {6, 8, 10, 12, 20} × circuit ∈ {C11, C13, C14, M-GHZ} × q ∈ {6, 8, 10, 11, 12, 13} × leak ∈
{0.1, 0.2, 0.3, 0.5, 0.7, 1.0} × 3 reservoir seeds = 2160 tested readouts (360 tasks), plus 13 λ each
on validation (28,080 validated readouts).

- **Paired design.** α depends only on (circuit, q, seed), so the same reservoir is used for every
  L and leak rate. Every configuration is tested on the same 72 windows.
- **Gated report (`gated.py`):** every tested readout gets a stability, a statistics and a
  dynamics gate; the report gives window-paired contrasts, cluster-bootstrap intervals and a
  balanced variance decomposition. The variance decomposition is computed only if stage A forms a
  complete grid, as in `configs/paper.yaml`. For test S (`configs/scale_leak.yaml` with the filter
  `TEST_S`), which does not form a complete grid, the report gives the marginal means. Headlines
  are selected on validation only.
- **Stage B:** training-length scaling (250 to 4000 LT, nested in one pass) of the top-2
  validation configurations for L ∈ {8, 10}, with 5 seeds.
- **Stage D:** GHZ ablation. Circuits 201 and 202 for L ∈ {8, 10} and q ∈ {8, 10, 12}, with all
  leak rates and the stage-A seeds (36 tasks). Each task is paired one-to-one with the stage-A
  circuit-200 task of the same (L, q, seed).
- **Stage C:** circuit analysis on the same KS-encoded inputs and α:
  - probability-feature kernel concentration
  - feature effective dimension
  - Sim et al. expressibility over α
  - Meyer–Wallach entanglement
  - input-distance decay
  - quantum and classical Fisher information with respect to the input; the metrology paper uses
    the QFI. The CFI/QFI ratio is the share of the state's input sensitivity that a Z-basis
    probability readout can use; GHZ-type phase sensitivity is invisible to it.
  - a one-step generalisation probe: memoryless ridge on p(u), giving train vs validation NRMSE
    and their gap

  The state-fidelity kernel cannot discriminate circuits: it does not depend on the fixed block
  U(α) at all, since U(α) cancels in ⟨ψ(u)|ψ(u′)⟩.

## Outputs
`experiments/<name>/`:
- `config.json`: the frozen config, its hash and the environment. A changed config is refused,
  but stage grids may be extended.
- `tasks/<id>/`:
  - `task.json`
  - `train.npz`: λ/β, effective dimensions, timings (all readouts W until the task is done)
  - `val.npz`: per-window VPT for every readout, selection
  - `test.pkl`
  - `result.json`: one row per (length, leak), and the validation table
  - `readouts.npz`: selected W and α, to re-evaluate without retraining
  - `DONE`
- `summary/`:
  - `stage_{A,B,D}.csv`, `stage_{A,B,D}_val.csv`, `stage_C.csv`
  - `gated/`: `readouts.csv` (one row per tested readout with its gates), scorecards, contrasts,
    variance decomposition (`variance_A.csv`, complete grids only), `report.md`
- `derived/lt/<id>.npz`: long-term closed loops re-run from the stored readouts
- `logs/`

## Reproducibility and restarts
- **Seeds.** Every random quantity is seeded from the config: trajectory ICs, α (from (circuit,
  q, seed)), Lyapunov tangent bases and the expressibility α samples.
- **Reruns.** Results can differ at round-off level between devices and platforms (CPU or GPU),
  so the device is recorded per task. Because the closed loops are chaotic, round-off can change
  the long-term quantities of individual readouts (`README.md`, "Reproducibility").
- **Checkpoints.** Each task stage (train, validate, test, finalize) is checkpointed atomically.
  After a crash, the task resumes at the first missing stage (tested by killing a task during its
  test stage).
