"""Experiment configuration: defaults, YAML loading, validation and hashing.

A configuration is a nested dict (see DEFAULTS and configs/*.yaml). Sections:

  ks           KS solver parameters and the Lyapunov exponent that defines the Lyapunov time (LT). Optional
               ks.substeps (default 1, absent from the defaults so existing hashes are unchanged): the solver
               integrates with dt / substeps and the data are stored every dt
  data         independent KS trajectories for the train / val / test splits (lengths in LT)
  cae_weights  autoencoder2 weight file per latent dimension (paths relative to the repo root)
  output_dir, cache_dir  relative to the data root (DATA_ROOT: $CAE_QESN_DATA, default <repo>/data)
  references   reference Lyapunov spectra (physical KS and latent) and long-term statistics
  model        reservoir options shared by every task (alpha range, simulator backend, devices)
  evaluation   validation / test protocol (VPT threshold, horizons, long-term runs, QESN LEs)
  stages       A: factorial grid; B: training-length scaling of validation-selected configs;
               C: circuit (feature-map) analysis on KS-encoded inputs

Everything that changes results is part of a hash: the data section (+ ks) keys the data cache,
the whole config keys an experiment directory (a frozen copy is stored there and a changed
config is refused unless --force).
"""
import copy
import hashlib
import json
import os
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("CAE_QESN_DATA", REPO_ROOT / "data")).expanduser().resolve()

DEFAULTS = {
    "name": "experiment",
    "output_dir": None,                 # default: experiments/<name> (relative to DATA_ROOT)
    "cache_dir": "cache",
    "ks": {"L": 22.0, "N": 512, "dt": 0.25,
           # LE1 of the physical KS system; defines 1 LT = 1/(lyapunov_exponent * dt) = 82 steps
           "lyapunov_exponent": 0.04833},
    "data": {
        "master_seed": 20261009,        # all trajectory seeds derive from this (seed 1 is reserved, see below)
        "transient_time": 1000.0,       # time units discarded from each random initial condition
        # Spatial mean of u. KS conserves it, and a mean c makes the patterns drift at speed c
        # (Galilean invariance), so trajectories with different means have different latent
        # dynamics in a fixed frame. Two options, combinable:
        #   ic_mean: imposed mean of the initial conditions. null: each random IC keeps its own
        #            mean (std ~0.044; arbitrary initial conditions). "cae": the reference mean,
        #            -0.040842, which seed 1 defines (the mean of the N = 512 standard normal draws
        #            of NumPy's default_rng(1)). A float sets it explicitly.
        #   frame:   Galilean frame the data are stored and learned in (pipeline/galilean.py):
        #            every trajectory is mapped exactly to the frame with this mean, whatever its
        #            own mean. "cae" (default) = the frame of the reference mean; null = lab frame
        #            (only sensible together with a fixed ic_mean).
        # The reference mean is a convention and the keyword "cae" is historical. Seed 1 is reserved
        # for it; the reservoir training, validation and test trajectories have separate seeds
        # (pipeline/data.py, split_seeds). The seeds with which the autoencoders were trained are
        # unknown.
        "ic_mean": None,
        "frame": "cae",
        "washout_lt": 10,               # reservoir washout before every training segment / forecast
        "train": {"n_traj": 16, "length_lt": 250},
        "val": {"n_traj": 12, "windows_per_traj": 2, "horizon_lt": 10, "stride_lt": 25},
        "test": {"n_traj": 24, "windows_per_traj": 3, "horizon_lt": 20, "stride_lt": 40},
        "sim_batch": 32,                # trajectories integrated together (bit-identical to one by one)
    },
    "cae_weights": {
        6: "CAE/weights/autoencoder2_results_latent6_1.pth",
        8: "CAE/weights/best_autoencoder2_CAE_model_D8.pth",
        10: "CAE/weights/autoencoder2_results_latent10_1.pth",
        12: "CAE/weights/autoencoder2_results_latent12_1.pth",
        20: "CAE/weights/autoencoder2_results_latent20_1.pth",
    },
    "references": {
        "ks_les": {"m": 12, "tau": 2000.0, "T": 20.0, "n_steps": 2000, "epsilon": 1e-5},
        "latent_les": {"m_max": 12, "tau": 2000.0, "T": 20.0, "n_steps": 8000, "epsilon": 1e-5},
        "lt_quantiles": 1000,           # quantile levels used for the Wasserstein-1 distances
        "spectrum_modes": 16,           # spatial Fourier modes compared in the energy spectrum
    },
    "model": {
        "alpha_range": float(4 * np.pi),
        "alpha_master_seed": 1,
        "backend": "fast",
        "device": None,                 # batched work (training, washouts): None = GPU if visible
        "seq_device": "cpu",            # closed loops and LEs
        "chunk_size": None,
        "beta_mode": "trace",           # ridge = lambda * tr(G)/N (comparable across q, leak, length)
        # latent inputs are min-max scaled to [0, input_scale] rad
        "input_scale": 1.0,
    },
    "evaluation": {
        "vpt_threshold": 0.5,
        "chunk_lt": 1,                  # closed loops run in chunks of this many LT (early stopping)
        "val_stop_margin_lt": 0,        # validation: stop once the latent VPT is known
        "test_stop_margin_lt": 3,       # test: run this many LT past the latent VPT (decoded VPTs)
        "onestep_rows": 82,             # washout rows used for the teacher-forced one-step error
        "long_term": {"n_runs": 4, "length_lt": 120, "discard_lt": 10},
        "les": {"n_exponents": 8, "n_steps": 6000, "burn_in_steps": 400, "block_steps": 200,
                "seed": 0},
        # validation stability screen: the top_k lambdas of each (length, leak), in validation-VPT order,
        # are run in closed loop from n_runs validation washouts for length_lt LT; the best one whose runs
        # all stay on the attractor (metrics.run_is_stable) is selected. If none passes, the lambda with the
        # largest validation VPT is kept and the readout is flagged (screen_failed). A disabled screen is
        # left out of the experiment hash.
        "stability_screen": {"enabled": True, "top_k": 3, "n_runs": 2, "length_lt": 40, "discard_lt": 5,
                             "w1_max": 1.0, "std_min": 0.5, "std_max": 2.0, "outside_max": 0.01},
        "workers": None,                # thread pool for closed loops; None = 2/3 of the cores
        "save_readouts": True,          # keep the selected readouts W in the task results
        "keep_all_readouts": False,     # keep every (length, leak, lambda) W after the task is done
    },
    "stages": {
        "A": {
            "latent_dims": [6, 8, 10, 12, 20],
            # 110/130/140: Sim et al. ansatzes; 200: metrology reservoir with GHZ preparation
            # (arXiv:2607.06500, recurrence-free, full statevector)
            "circuits": [110, 130, 140, 200],
            "qubits": [6, 8, 10, 11, 12, 13],
            "leak_rates": [0.1, 0.2, 0.3, 0.5, 0.7, 1.0],
            "lambdas": [1e-13, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
            "train_lt": [2000],
            "seeds": [0, 1, 2],
        },
        "B": {
            "select_from": "A",
            "latent_dims": [8, 10],
            "top_k": 2,                 # configs (circuit, q, leak) per latent dim, by validation VPT
            "train_lt": [250, 500, 1000, 2000, 3000, 4000],
            "seeds": [0, 1, 2, 3, 4],
            "lambdas": None,            # None: same as stage A
        },
        "D": {
            # Ablation of the metrology reservoir: 201 (no GHZ preparation) and 202 (random
            # low-depth preparation) with the same block weights, data and windows as the stage-A
            # 200 tasks of the same (L, q, seed): one-to-one paired comparison.
            "paired_with": "A",
            "reference_circuit": 200,
            "latent_dims": [8, 10],
            "circuits": [201, 202],
            "qubits": [8, 10, 12],
            "seeds": None,              # None: stage-A seeds
            "leak_rates": None,         # None: stage-A values (leak rates, lambdas, train_lt)
            "lambdas": None,
            "train_lt": None,
        },
        "C": {
            "latent_dims": None,        # None: same as stage A
            "circuits": None,           # None: stage-A and stage-D circuits
            "qubits": None,
            "seeds": None,
            "n_inputs": 400,            # KS-encoded validation inputs per circuit
            "fidelity_bins": 75,        # Sim et al. (2019) expressibility histogram
            "expr_inputs": 4,           # inputs at which expressibility over random alphas is measured
            "expr_alphas": 100,         # random alpha draws per input (4950 fidelity pairs each)
            "fisher_inputs": 40,        # inputs at which the quantum / classical Fisher information is computed
            "gen_samples": 1000,        # train / val inputs of the one-step generalisation probe
        },
    },
}


def _merge(base, override):
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k != "cae_weights":
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _normalise(cfg):
    cfg["cae_weights"] = {int(k): str(v) for k, v in cfg["cae_weights"].items()}
    A = cfg["stages"]["A"]
    for k in ("latent_dims", "circuits", "qubits", "seeds", "train_lt"):
        A[k] = [int(x) for x in A[k]]
    A["leak_rates"] = [float(x) for x in A["leak_rates"]]
    A["lambdas"] = [float(x) for x in A["lambdas"]]
    B = cfg["stages"]["B"]
    B["lambdas"] = A["lambdas"] if B.get("lambdas") is None else [float(x) for x in B["lambdas"]]
    B["train_lt"] = [int(x) for x in B["train_lt"]]
    D = cfg["stages"]["D"]
    for k in ("seeds", "leak_rates", "lambdas", "train_lt"):
        if D.get(k) is None:
            D[k] = list(A[k])
    for k in ("latent_dims", "circuits", "qubits", "seeds", "train_lt"):
        D[k] = [int(x) for x in D[k]]
    D["leak_rates"] = [float(x) for x in D["leak_rates"]]
    D["lambdas"] = [float(x) for x in D["lambdas"]]
    C = cfg["stages"]["C"]
    for k in ("latent_dims", "qubits", "seeds"):
        if C.get(k) is None:
            C[k] = list(A[k])
    if C.get("circuits") is None:
        C["circuits"] = list(dict.fromkeys(A["circuits"] + D["circuits"]))
    if cfg["output_dir"] is None:
        cfg["output_dir"] = f"experiments/{cfg['name']}"
    return cfg


def validate(cfg):
    d, ev = cfg["data"], cfg["evaluation"]
    n_lyap = lyap_steps(cfg)
    train_rows = d["train"]["n_traj"] * d["train"]["length_lt"]
    D, A = cfg["stages"]["D"], cfg["stages"]["A"]
    if D["paired_with"] == "A" and D["reference_circuit"] is not None:
        miss = [(k, sorted(set(D[k]) - set(A[k]))) for k in ("latent_dims", "qubits", "seeds", "leak_rates")
                if set(D[k]) - set(A[k])]
        if D["reference_circuit"] not in A["circuits"] or miss or D["lambdas"] != A["lambdas"] \
                or D["train_lt"] != A["train_lt"]:
            raise ValueError(f"stage D is paired with the stage-A {D['reference_circuit']} tasks: its latent dims, "
                             f"qubits, seeds and leak rates must be in stage A, with the same lambdas and train_lt "
                             f"(missing {miss})")
    for stage in ("A", "B", "D"):
        for t in cfg["stages"][stage]["train_lt"]:
            if t > train_rows:
                raise ValueError(f"stage {stage}: train_lt {t} > available {train_rows} LT "
                                 f"(data.train.n_traj x length_lt)")
    for split in ("val", "test"):
        s = d[split]
        if s["stride_lt"] < d["washout_lt"] + s["horizon_lt"]:
            raise ValueError(f"data.{split}: stride_lt must be >= washout_lt + horizon_lt (windows overlap)")
    lt = ev["long_term"]
    if lt["n_runs"] + 1 > d["test"]["n_traj"]:
        raise ValueError("evaluation.long_term.n_runs + 1 (LE run) must be <= data.test.n_traj")
    if lt["discard_lt"] >= lt["length_lt"]:
        raise ValueError("long_term.discard_lt must be < length_lt")
    les = ev["les"]
    if les["burn_in_steps"] % les["block_steps"] or les["n_steps"] % les["block_steps"]:
        raise ValueError("les.burn_in_steps and les.n_steps must be multiples of les.block_steps")
    for L in cfg["stages"]["A"]["latent_dims"]:
        if L not in cfg["cae_weights"]:
            raise ValueError(f"no CAE weights for latent dim {L}")
    if d.get("frame") is None and d.get("ic_mean") is None:
        raise ValueError("data.frame = null with data.ic_mean = null mixes drift speeds (different "
                         "latent dynamics per trajectory); set frame: cae or fix ic_mean")
    if n_lyap < 10:
        raise ValueError("Lyapunov time shorter than 10 steps; check ks.lyapunov_exponent and dt")
    return cfg


def load_config(path=None, overrides=None):
    """Defaults <- YAML file <- overrides (dict). Returns a validated, normalised dict."""
    user = {}
    if path is not None:
        import yaml
        user = yaml.safe_load(Path(path).read_text()) or {}
    cfg = _merge(DEFAULTS, user)
    cfg = _merge(cfg, overrides or {})
    return validate(_normalise(cfg))


def lyap_steps(cfg):
    """Steps per Lyapunov time: int(1 / (LE1 dt))."""
    return int(1.0 / (cfg["ks"]["lyapunov_exponent"] * cfg["ks"]["dt"]))


def canonical(obj):
    return json.dumps(obj, sort_keys=True, default=str)


def digest(obj, n=12):
    return hashlib.sha1(canonical(obj).encode()).hexdigest()[:n]


def data_key(cfg):
    """Everything the KS data and their encodings depend on."""
    return {"ks": cfg["ks"], "data": {k: v for k, v in cfg["data"].items() if k != "sim_batch"},
            "solver": "KS_solver_currentBest/ETDRK4", "version": 3}


def experiment_hash(cfg):
    """Hash of everything that defines how a task is computed (not which tasks exist: the stage
    grids can be extended, e.g. more seeds, without invalidating finished tasks; each task checks
    its own leak rates / lambdas / lengths against task.json)."""
    c = {k: v for k, v in cfg.items() if k not in ("name", "output_dir", "cache_dir", "stages")}
    c = copy.deepcopy(c)
    c["evaluation"] = {k: v for k, v in c["evaluation"].items() if k not in ("workers",)}
    if not (c["evaluation"].get("stability_screen") or {}).get("enabled", False):
        c["evaluation"].pop("stability_screen", None)
    c["model"] = {k: v for k, v in c["model"].items() if k not in ("device", "seq_device", "chunk_size")}
    return digest(c)


def resolve(path):
    """Code-side paths (CAE weights): relative to the repository root."""
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def resolve_data(path):
    """Data-side paths (cache_dir, output_dir): relative to DATA_ROOT."""
    p = Path(path)
    return p if p.is_absolute() else DATA_ROOT / p
