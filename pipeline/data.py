"""KS data for the pipeline: independent trajectories, disjoint splits, encodings and references.

Design (see pipeline/README.md):
* Every trajectory starts from its own random initial condition u0 ~ N(0, 1)^N (as
  KS.initialize_random) with a seed derived from data.master_seed, and a transient of
  data.transient_time time units is discarded so it starts on the attractor. The splits use
  separate seed streams, so the training, validation and test trajectories of the reservoir are
  independent. Seed 1 is reserved to define the reference mean (ic_mean_value) and is excluded from
  these streams (split_seeds). The seeds with which the autoencoders were trained are unknown.
* Trajectories are integrated together as one batch (KS.etdrk4 on a (B, N) array): bit-identical to
  integrating them one by one (checked in tests), ~4x faster.
* Physical snapshots are stored once as float32 memory-mapped .npy (n_traj, T, N) per split, in
  <cache_dir>/pipeline_data_<hash of the data config>/. Encodings are stored per CAE (keyed by the
  weight file md5). Every product is written to a temporary name and renamed when complete, so an
  interrupted run never leaves a half-written file that looks valid.
* Normalisations are fitted on the training split only: maxnorm (CAE input scaling, max |u|) and
  the per-component min-max scaling of the latent variables to [0, 1] (reservoir inputs).
  Validation / test data are transformed with the training values (they may leave [0, 1] slightly).
"""
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
from scipy.fft import fft, ifft

from pipeline.config import data_key, digest, lyap_steps, resolve, resolve_data
from pipeline import galilean
from pipeline import metrics as M
from pipeline.lyapunov import ks_lyapunov_history, reference_summary

SPLIT_CODES = {"train": 1, "val": 2, "test": 3, "ks_le": 4, "latent_le": 5}
# Seed reserved to define the reference mean (ic_mean_value); it is excluded from the trajectory seeds
# (split_seeds). The name is historical: the seeds with which the autoencoders were trained are unknown.
CAE_TRAINING_SEEDS = {1}


def split_seeds(master_seed, split, n):
    """n distinct 32-bit seeds for one split (disjoint streams per split)."""
    seeds = np.random.SeedSequence([int(master_seed), SPLIT_CODES[split]]).generate_state(n + 8, dtype=np.uint32)
    seeds = [int(s) for s in seeds if int(s) not in CAE_TRAINING_SEEDS][:n]
    if len(set(seeds)) != n:
        raise RuntimeError("seed collision")
    return seeds


def _atomic_json(path, obj):
    tmp = Path(str(path) + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    os.replace(tmp, path)


def _atomic_npz(path, **arrays):
    tmp = Path(str(path) + f".tmp{os.getpid()}.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def ic_mean_value(spec, N):
    """Conserved spatial mean for the initial conditions (see config data.ic_mean) or of the Galilean frame
    (data.frame). The keyword "cae" (a historical name) gives the reference mean, a convention: the mean of the
    N standard normal draws of NumPy's default_rng(1), i.e. -0.040842 for N = 512."""
    if spec is None:
        return None
    if spec == "cae":
        return float(np.mean(np.random.default_rng(min(CAE_TRAINING_SEEDS)).standard_normal(N)))
    return float(spec)


def initial_condition(seed, N, mean=None):
    """u0 ~ N(0, 1)^N as KS.initialize_random(seed), shifted to the given spatial mean."""
    u0 = np.random.default_rng(seed).standard_normal(N)
    return u0 if mean is None else u0 - u0.mean() + mean


def simulate_trajectories(ks, seeds, n_transient, n_keep, out, batch=32, log=print, mean=None, frame=None, sub=1):
    """Integrate len(seeds) trajectories; out[i, t] = u_i(t) for t < n_keep after the transient.
    out: array-like (len(seeds), n_keep, N), e.g. a float32 memmap.

    sub:   solver steps per stored step (config ks.substeps). ``ks`` integrates with its own dt; a snapshot is
           stored every ``sub`` steps, so the stored sampling interval is sub * ks.dt and n_transient / n_keep
           count stored steps. sub = 1 is the original behaviour (bit-identical).

    mean:  spatial mean imposed on the initial conditions (None: each keeps its random mean).
    frame: if not None, every stored snapshot is mapped to the Galilean frame with mean `frame`
           (pipeline.galilean.to_reference with t = time since the initial condition), exactly,
           as a Fourier phase on the integrated coefficients.
    Returns the conserved means of the trajectories in the lab frame."""
    means = []
    for g0 in range(0, len(seeds), batch):
        group = seeds[g0:g0 + batch]
        U0 = np.stack([initial_condition(s, ks.N, mean) for s in group])
        c = U0.mean(axis=1)
        means.extend(c.tolist())
        v = fft(U0, axis=-1)
        t0 = time.perf_counter()
        for _ in range(n_transient * sub):
            v = ks.etdrk4(v)
        for t in range(n_keep):
            if frame is None:
                out[g0:g0 + len(group), t] = np.real(ifft(v, axis=-1))
            else:
                ph = galilean.fourier_phase(ks.k[None, :], c[:, None], frame, (n_transient + t) * ks.dt * sub)
                out[g0:g0 + len(group), t] = np.real(ifft(v * ph, axis=-1)) - c[:, None] + frame
            if t + 1 < n_keep:
                for _ in range(sub):
                    v = ks.etdrk4(v)
        if not np.all(np.isfinite(out[g0:g0 + len(group), -1])):
            raise FloatingPointError("KS integration blew up")
        log(f"  trajectories {g0}-{g0 + len(group) - 1}: {n_transient + n_keep} steps in {time.perf_counter() - t0:.1f}s")
    return means


class DataStore:
    """Physical KS data of all splits (latent-dimension independent)."""

    def __init__(self, cfg, log=print):
        self.cfg, self.log = cfg, log
        self.ks_cfg, self.d = cfg["ks"], cfg["data"]
        self.n_lyap = lyap_steps(cfg)
        self.n_wash = int(self.d["washout_lt"] * self.n_lyap)
        self.key = data_key(cfg)
        self.root = resolve_data(cfg["cache_dir"]) / f"pipeline_data_{digest(self.key)}"
        self._latent = {}

    # ------------------------------------------------------------------ layout
    def n_steps(self, split):
        d = self.d[split]
        if split == "train":
            return self.n_wash + int(d["length_lt"] * self.n_lyap) + 1
        return int(d["windows_per_traj"] * d["stride_lt"] * self.n_lyap)

    def train_rows_per_traj(self):
        return int(self.d["train"]["length_lt"] * self.n_lyap)

    def windows(self, split):
        """Forecast windows: dicts (traj, start); washout = [start, start + n_wash), forecast
        targets = [start + n_wash, start + n_wash + horizon)."""
        d = self.d[split]
        stride = int(d["stride_lt"] * self.n_lyap)
        return [{"traj": i, "start": j * stride, "id": i * d["windows_per_traj"] + j}
                for i in range(d["n_traj"]) for j in range(d["windows_per_traj"])]

    def horizon(self, split):
        return int(self.d[split]["horizon_lt"] * self.n_lyap)

    @property
    def ic_mean(self):
        return ic_mean_value(self.d.get("ic_mean"), self.ks_cfg["N"])

    @property
    def frame_mean(self):
        """Mean of the Galilean frame the data are stored in (None: lab frame)."""
        return ic_mean_value(self.d.get("frame"), self.ks_cfg["N"])

    @property
    def data_mean(self):
        """Spatial mean of every stored snapshot (None if it varies between trajectories)."""
        return self.frame_mean if self.frame_mean is not None else self.ic_mean

    def ks(self, seed=None):
        """Solver whose state is the initial condition of ``seed`` with the spatial mean of the stored
        data (used by the reference Lyapunov runs, so they integrate the system the CAE and the
        reservoir see; a Galilean frame change does not change the dynamics, only the drift)."""
        from Kuramoto_Sivashinsky.solver.KS_solver_currentBest import KS
        ks = KS(L=self.ks_cfg["L"], N=self.ks_cfg["N"], dt=self.ks_cfg["dt"] / self.substeps, seed=seed)
        if seed is not None:
            ks.initialize_custom(initial_condition(seed, ks.N, self.data_mean))
        return ks

    @property
    def substeps(self):
        """Solver steps per stored step (ks.substeps, default 1): the data are integrated with dt / substeps and
        stored every dt, so the stored map is the dt flow map of the PDE up to a much smaller truncation error
        (ETDRK4)."""
        return int(self.ks_cfg.get("substeps", 1))

    def transient_steps(self):
        """Transient in stored steps (of ks.dt)."""
        return int(round(self.d["transient_time"] / self.ks_cfg["dt"]))

    def to_lab_frame(self, split, traj, start, U_ref):
        """Stored (reference-frame) snapshots of split/traj starting at row `start` -> lab frame."""
        if self.frame_mean is None:
            return np.asarray(U_ref)
        c = self.meta["traj_means"][split][traj]
        t = (self.transient_steps() + start + np.arange(len(U_ref))) * self.ks_cfg["dt"]
        return galilean.from_reference(U_ref, c, self.frame_mean, t, self.ks_cfg["L"])

    # ------------------------------------------------------------------ physical data
    @property
    def meta_path(self):
        return self.root / "meta.json"

    def ensure_physical(self):
        if self.meta_path.exists():
            return json.loads(self.meta_path.read_text())
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "data_key.json").write_text(json.dumps(self.key, indent=1, default=str))
        ks = self.ks()
        n_tr = self.transient_steps()
        meta = {"seeds": {}, "n_steps": {}, "n_lyap": self.n_lyap, "n_wash": self.n_wash, "ic_mean": self.ic_mean,
                "frame_mean": self.frame_mean, "traj_means": {}}
        means_path = self.root / "traj_means.json"
        saved_means = json.loads(means_path.read_text()) if means_path.exists() else {}
        for split in ("train", "val", "test"):
            path = self.root / f"phys_{split}.npy"
            seeds = split_seeds(self.d["master_seed"], split, self.d[split]["n_traj"])
            meta["seeds"][split], meta["n_steps"][split] = seeds, self.n_steps(split)
            if path.exists() and split in saved_means:
                meta["traj_means"][split] = saved_means[split]
                continue
            self.log(f"simulating {split}: {len(seeds)} trajectories x {self.n_steps(split)} steps "
                     f"(+{n_tr} transient)")
            tmp = self.root / f"phys_{split}.tmp{os.getpid()}.npy"
            out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32,
                                            shape=(len(seeds), self.n_steps(split), self.ks_cfg["N"]))
            means = simulate_trajectories(ks, seeds, n_tr, self.n_steps(split), out, self.d.get("sim_batch", 32),
                                          self.log, mean=self.ic_mean, frame=self.frame_mean, sub=self.substeps)
            out.flush()
            del out
            os.replace(tmp, path)
            meta["traj_means"][split] = saved_means[split] = means
            _atomic_json(means_path, saved_means)
        tr = self.phys("train")
        if self.data_mean is not None:
            drift = max(float(np.max(np.abs(self.phys(sp)[:, ::97].mean(axis=-1) - self.data_mean)))
                        for sp in ("train", "val", "test"))
            if drift > 1e-4:
                raise RuntimeError(f"spatial mean not conserved (max deviation {drift:.2e})")
        meta["maxnorm"] = float(max(np.max(np.abs(tr[i])) for i in range(tr.shape[0])))
        meta["sigma_u"] = float(np.sqrt(np.mean([np.mean(tr[i].astype(np.float64) ** 2) for i in range(tr.shape[0])])))
        meta["created"] = time.strftime("%Y-%m-%d %H:%M:%S")
        _atomic_json(self.meta_path, meta)
        return meta

    @property
    def meta(self):
        return self.ensure_physical()

    def phys(self, split):
        return np.load(self.root / f"phys_{split}.npy", mmap_mode="r")

    def physical_reference(self):
        """Long-term physical statistics of the test pool and their sampling floor (cached)."""
        path = self.root / "phys_reference.npz"
        if path.exists():
            z = np.load(path, allow_pickle=True)
            return z["ref"].item(), z["floor"].item()
        r = self.cfg["references"]
        U = self.phys("test")
        n_q, n_m = r["lt_quantiles"], r["spectrum_modes"]
        pool = U.reshape(-1, U.shape[-1])
        ref = M.physical_stats(pool, n_q, n_m, frame_stride=4)
        floor = self._floor(lambda X: M.physical_compare(M.physical_stats(X, n_q, n_m, 2), ref), U)
        _atomic_npz(path, ref=np.array(ref, dtype=object), floor=np.array(floor, dtype=object))
        return ref, floor

    def _floor(self, compare, series):
        """Sampling floor of a long-term metric: the metric between the reference pool and samples
        of *true* data shaped like one prediction sample (n_runs trajectories x (length - discard)).
        Disjoint groups of test trajectories; returns mean and max over groups per metric."""
        lt = self.cfg["evaluation"]["long_term"]
        n_len = int((lt["length_lt"] - lt["discard_lt"]) * self.n_lyap)
        n_len = min(n_len, series.shape[1])
        n_runs = lt["n_runs"]
        groups = [list(range(g, g + n_runs)) for g in range(0, series.shape[0] - n_runs + 1, n_runs)]
        vals = [compare(np.concatenate([np.asarray(series[i, :n_len]) for i in g])) for g in groups]
        keys = [k for k in vals[0] if np.isscalar(vals[0][k])]
        return {**{f"{k}_floor": float(np.mean([v[k] for v in vals])) for k in keys},
                **{f"{k}_floor_max": float(np.max([v[k] for v in vals])) for k in keys}}

    def ks_lyapunov_reference(self):
        """Physical KS spectrum with per-step history (L-independent, cached)."""
        path = self.root / "ks_les.npz"
        if path.exists():
            return dict(np.load(path))
        r = self.cfg["references"]["ks_les"]
        seed = split_seeds(self.d["master_seed"], "ks_le", 1)[0]
        ks = self.ks(seed)
        t0 = time.perf_counter()
        logs = ks_lyapunov_history(ks, m=r["m"], tau=r["tau"], T=r["T"], n_steps=r["n_steps"],
                                   epsilon=r["epsilon"], seed=1)
        out = {"logs": logs, "T": np.float64(r["T"]), "les": logs.sum(0) / (r["n_steps"] * r["T"])}
        _atomic_npz(path, **out)
        le1 = float(out["les"][0])
        self.log(f"KS LEs ({time.perf_counter() - t0:.0f}s): LE1 = {le1:.5f} (config "
                 f"{self.ks_cfg['lyapunov_exponent']}), KY = {reference_summary(logs, r['T'])['ky']:.3f}")
        if abs(le1 - self.ks_cfg["lyapunov_exponent"]) > 0.05 * self.ks_cfg["lyapunov_exponent"]:
            self.log("WARNING: computed LE1 differs from ks.lyapunov_exponent by more than 5%")
        return out

    def latent(self, L):
        if L not in self._latent:
            self._latent[L] = LatentData(self, L)
        return self._latent[L]


class LatentData:
    """Encoded (and min-max scaled) splits of one CAE, with its reference statistics."""

    def __init__(self, store, L):
        from QRC.cache import file_md5
        self.store, self.L, self.log = store, int(L), store.log
        self.cfg = store.cfg
        self.weights = resolve(self.cfg["cae_weights"][self.L])
        self.md5 = file_md5(self.weights)
        self.dir = store.root / f"latent{self.L}_{self.md5[:10]}"
        self.meta = store.ensure_physical()
        self.maxnorm = self.meta["maxnorm"]
        self.sigma_u = self.meta["sigma_u"]
        self.n_lyap, self.n_wash = store.n_lyap, store.n_wash
        self._cae = None
        self._ensure_encoded()
        info = json.loads((self.dir / "scaler.json").read_text())
        self.zmin, self.zmax = np.array(info["zmin"]), np.array(info["zmax"])
        # reservoir inputs are min-max scaled to [0, input_scale] (rotation angles in rad)
        self.input_scale = float(self.cfg["model"].get("input_scale", 1.0))
        self.sigma_latent = float(info["sigma_latent"]) * self.input_scale
        self._scaled = {}

    @property
    def cae(self):
        if self._cae is None:
            import torch
            from CAE.neuralnetwork.encoding import load_cae
            self._cae = load_cae(self.weights, self.L, torch.device("cpu"))
        return self._cae

    def _ensure_encoded(self):
        if (self.dir / "scaler.json").exists():
            return
        from CAE.neuralnetwork.encoding import encode
        self.dir.mkdir(parents=True, exist_ok=True)
        for split in ("train", "val", "test"):
            path = self.dir / f"z_{split}.npy"
            if path.exists():
                continue
            U = self.store.phys(split)
            t0 = time.perf_counter()
            Z = encode(self.cae, U.reshape(-1, U.shape[-1]), batch_size=50_000, scale=self.maxnorm)
            tmp = self.dir / f"z_{split}.tmp{os.getpid()}.npy"
            np.save(tmp, Z.reshape(U.shape[0], U.shape[1], self.L))
            os.replace(tmp, path)
            self.log(f"encoded {split} for L={self.L}: {Z.shape} ({time.perf_counter() - t0:.0f}s)")
        Ztr = np.load(self.dir / "z_train.npy").astype(np.float64)
        zmin, zmax = Ztr.min(axis=(0, 1)), Ztr.max(axis=(0, 1))
        S = (Ztr - zmin) / (zmax - zmin)
        sigma = float(np.sqrt(np.mean(S.reshape(-1, self.L).var(axis=0))))
        _atomic_json(self.dir / "scaler.json", {"zmin": zmin, "zmax": zmax, "sigma_latent": sigma,
                                                "weights": str(self.cfg["cae_weights"][self.L]), "md5": self.md5,
                                                "maxnorm": self.maxnorm})

    # ------------------------------------------------------------------ access
    def raw(self, split):
        return np.load(self.dir / f"z_{split}.npy", mmap_mode="r")

    def scaled(self, split):
        """(n_traj, T, L) float64 reservoir inputs, scaled with the training min / max."""
        if split not in self._scaled:
            self._scaled[split] = (self.input_scale * (np.asarray(self.raw(split), dtype=np.float64) - self.zmin)
                                   / (self.zmax - self.zmin))
        return self._scaled[split]

    def unscale(self, Y):
        return np.asarray(Y, dtype=np.float64) / self.input_scale * (self.zmax - self.zmin) + self.zmin

    def decode(self, Y_scaled, batch_size=50_000):
        """Scaled latents (T, L) -> physical fields (T, N) (decoder output x maxnorm)."""
        from CAE.neuralnetwork.encoding import decode
        if len(Y_scaled) == 0:
            return np.zeros((0, self.store.ks_cfg["N"]), dtype=np.float32)
        return decode(self.cae, self.unscale(Y_scaled), batch_size=batch_size)[:, 0, :] * np.float32(self.maxnorm)

    def train_segments(self, n_traj):
        """[(U_washout, U_train, Y_train)] of the first n_traj training trajectories."""
        Z = self.scaled("train")
        nw, nr = self.n_wash, self.store.train_rows_per_traj()
        return [(Z[i, :nw], Z[i, nw:nw + nr], Z[i, nw + 1:nw + nr + 1]) for i in range(n_traj)]

    def window_data(self, split):
        """[(window, U_wash (n_wash, L), Y target (H, L))] for a split."""
        Z = self.scaled(split)
        H = self.store.horizon(split)
        out = []
        for w in self.store.windows(split):
            s = w["start"]
            out.append((w, Z[w["traj"], s:s + self.n_wash], Z[w["traj"], s + self.n_wash:s + self.n_wash + H]))
        return out

    # ------------------------------------------------------------------ references
    def latent_lyapunov_reference(self):
        path = self.dir / "latent_les.npz"
        if path.exists():
            return dict(np.load(path))
        import torch
        from CAE.neuralnetwork.latent_lyapunov import compute_latent_lyapunov_exponents
        r = self.cfg["references"]["latent_les"]
        m = min(r["m_max"], self.L)
        seed = split_seeds(self.cfg["data"]["master_seed"], "latent_le", 1)[0]
        ks = self.store.ks(seed)
        t0 = time.perf_counter()
        les, logs = compute_latent_lyapunov_exponents(ks, self.cae, torch.device("cpu"), self.maxnorm, self.L, m=m,
                                                      tau=r["tau"], T=r["T"], N_steps=r["n_steps"],
                                                      epsilon=r["epsilon"], verbose=False, return_history=True)
        out = {"logs": logs, "T": np.float64(r["T"]), "les": les}
        _atomic_npz(path, **out)
        self.log(f"latent LEs L={self.L} ({time.perf_counter() - t0:.0f}s): {np.round(les[:4], 5)}")
        return out

    def long_term_reference(self):
        """Reference statistics of the true test data (latent and physical), sampling floors and the
        CAE floor (decoded true latents vs true fields). Cached."""
        path = self.dir / ("lt_reference.npz" if self.input_scale == 1.0 else f"lt_reference_s{self.input_scale:g}.npz")
        if path.exists():
            z = np.load(path, allow_pickle=True)
            return {k: z[k].item() for k in z.files}
        n_q = self.cfg["references"]["lt_quantiles"]
        Zs = self.scaled("test")
        ref_latent = M.latent_stats(Zs.reshape(-1, self.L), n_q)
        latent_floor = self.store._floor(lambda X: M.latent_compare(M.latent_stats(X, n_q), ref_latent), Zs)
        ref_phys, phys_floor = self.store.physical_reference()
        # CAE floor on the test pool (every 4th frame)
        U = self.store.phys("test")
        Zsub = Zs[:, ::4].reshape(-1, self.L)
        Udec = self.decode(Zsub)
        Utrue = np.asarray(U[:, ::4]).reshape(-1, U.shape[-1])
        rec = float(np.mean(np.sqrt(np.mean((Udec.astype(np.float64) - Utrue) ** 2, axis=1))) / self.sigma_u)
        cae_floor = {f"{k}_cae": v for k, v in M.physical_compare(
            M.physical_stats(Udec, n_q, self.cfg["references"]["spectrum_modes"]), ref_phys).items()}
        cae_floor["cae_recon_nrmse"] = rec
        out = {"ref_latent": ref_latent, "ref_phys": ref_phys,
               "floors": {**latent_floor, **phys_floor, **cae_floor}}
        _atomic_npz(path, **{k: np.array(v, dtype=object) for k, v in out.items()})
        return out

    def prepare(self):
        """Compute and cache everything this latent dimension needs before any task runs."""
        self.latent_lyapunov_reference()
        self.long_term_reference()
