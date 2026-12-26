"""v2 references (used by the gated report), cached in the data cache directory next to the v1 references:
* physical_reference2(store): v2 physical statistics of the true test pool (pipeline.metrics.physical_stats2,
  energetic spectrum k <= 8, u_x/u_xx PDFs and their joint PDF) and their sampling floor.
* long_term_reference2(latent): the latent reference (as v1), the physical v2 reference, the sampling floors
  and the CAE floor computed on *mean-corrected* decoded true latents (decode_physical).
* ks_lyapunov_reference_fixed_mean(store): physical KS spectrum with zero-mean tangent vectors. Every
  trajectory is mapped to one Galilean frame (fixed spatial mean), so the latent dynamics cannot contain the
  neutral Galilean direction that the full-state reference (ks_les.npz, KY 5.25) has. This is the reference
  the latent models should be compared with (KY ~4.25; Cvitanovic et al. 2010: 4.24).
* window_horizons(store, split): per forecast window, how long the stored truth is pinned down:
  - 'discretisation': stored (dt = 0.25) vs a dt = dt/5 re-integration from the same state;
  - 'butterfly': dt = 0.25 re-integration vs the same from the state + 1e-7 white noise (local instability).
  Used as covariates for window-paired analyses (VPT / horizon).
"""
import time
import numpy as np
from scipy.fft import fft, ifft

from pipeline import metrics as M


def decode_physical(latent, Y_scaled):
    """Decoded fields with the conserved spatial mean reset to the data's frame mean (exact KS invariant)."""
    U = latent.decode(Y_scaled).astype(np.float64)
    c = latent.store.data_mean
    if c is None:
        return U
    return U - U.mean(axis=1, keepdims=True) + c


def _cfg2(cfg):
    r = cfg["references"]
    return int(r["lt_quantiles"]), int(r.get("spectrum_modes_v2", 8)), float(cfg["ks"]["L"])


def physical_reference2(store):
    path = store.root / "phys_reference_v2.npz"
    if path.exists():
        z = np.load(path, allow_pickle=True)
        return z["ref"].item(), z["floor"].item()
    n_q, n_m, Lx = _cfg2(store.cfg)
    U = store.phys("test")
    pool = np.asarray(U[:, ::4]).reshape(-1, U.shape[-1]).astype(np.float64)
    Ux, Uxx = M._spectral_derivatives(pool, Lx)
    edges = M.joint_edges(Ux.ravel(), Uxx.ravel())
    ref = M.physical_stats2(pool, n_q, Lx, n_m, edges)
    ref["edges"] = edges
    floor = store._floor(lambda X: M.physical_compare2(M.physical_stats2(X, n_q, Lx, n_m, edges, frame_stride=2), ref), U)
    np.savez(path, ref=np.array(ref, dtype=object), floor=np.array(floor, dtype=object))
    return ref, floor


def long_term_reference2(latent):
    suffix = "" if latent.input_scale == 1.0 else f"_s{latent.input_scale:g}"
    path = latent.dir / f"lt_reference_v2{suffix}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=True)
        return {k: z[k].item() for k in z.files}
    v1 = latent.long_term_reference()
    n_q, n_m, Lx = _cfg2(latent.cfg)
    ref_phys, phys_floor = physical_reference2(latent.store)
    U = latent.store.phys("test")
    Zsub = latent.scaled("test")[:, ::4].reshape(-1, latent.L)
    Udec = decode_physical(latent, Zsub)
    Utrue = np.asarray(U[:, ::4]).reshape(-1, U.shape[-1]).astype(np.float64)
    rec = float(np.mean(np.sqrt(np.mean((Udec - Utrue) ** 2, axis=1))) / latent.sigma_u)
    cae = {f"{k}_cae": v for k, v in M.physical_compare2(M.physical_stats2(Udec, n_q, Lx, n_m, ref_phys["edges"]),
                                                         ref_phys).items()}
    cae["cae_recon_nrmse_meanfix"] = rec
    lat_floor = {k: v for k, v in v1["floors"].items() if k.startswith("lt_w1_latent") or k.startswith("lt_std")
                 or k.startswith("lt_mean")}
    out = {"ref_latent": v1["ref_latent"], "ref_phys": ref_phys, "floors": {**lat_floor, **phys_floor, **cae}}
    np.savez(path, **{k: np.array(v, dtype=object) for k, v in out.items()})
    return out


def fixed_mean_history(ks, m=12, tau=2000.0, T=20.0, n_steps=1000, epsilon=1e-5, seed=1, log=None):
    """Benettin with zero-mean tangent vectors (finite differences, as pipeline.lyapunov.ks_lyapunov_history)."""
    u_hat = fft(ks.u.copy())
    for _ in range(int(tau / ks.dt)):
        u_hat = ks.etdrk4(u_hat)
    u = np.real(ifft(u_hat))
    Q = np.random.default_rng(seed).standard_normal((ks.N, m))
    Q -= Q.mean(axis=0, keepdims=True)
    Q, _ = np.linalg.qr(Q)
    n_sub = int(T / ks.dt)
    logs = np.zeros((n_steps, m))
    for j in range(n_steps):
        V = np.empty((m + 1, ks.N), dtype=complex)
        V[0] = u_hat
        V[1:] = fft(u[None, :] + epsilon * Q.T, axis=-1)
        for _ in range(n_sub):
            V = ks.etdrk4(V)
        Wb = np.real(ifft(V, axis=-1))
        u = Wb[0].copy()
        Psi = (Wb[1:] - u[None, :]) / epsilon
        Psi -= Psi.mean(axis=1, keepdims=True)
        Qn, R = np.linalg.qr(Psi.T)
        Q, logs[j] = Qn * np.sign(np.diag(R)), np.log(np.abs(np.diag(R)))
        u_hat = V[0].copy()
        if log and (j + 1) % 200 == 0:
            log(f"  fixed-mean LE step {j + 1}/{n_steps}: {np.round(logs[:j + 1].sum(0)[:6] / ((j + 1) * T), 4)}")
    return logs


def ks_lyapunov_reference_fixed_mean(store, log=None):
    path = store.root / "ks_les_fixed_mean.npz"
    if path.exists():
        return dict(np.load(path))
    from pipeline.data import split_seeds
    r = store.cfg["references"]["ks_les"]
    seed = split_seeds(store.cfg["data"]["master_seed"], "ks_le", 1)[0]       # same trajectory as ks_les.npz
    t0 = time.perf_counter()
    logs = fixed_mean_history(store.ks(seed), m=r["m"], tau=r["tau"], T=r["T"], n_steps=r["n_steps"],
                              epsilon=r["epsilon"], log=log)
    out = {"logs": logs, "T": np.float64(r["T"]), "les": logs.sum(0) / (len(logs) * r["T"])}
    np.savez(path, **out)
    if log:
        log(f"fixed-mean KS LEs ({time.perf_counter() - t0:.0f}s): {np.round(out['les'][:8], 4)}")
    return out


def window_horizons(store, split="test", grid_dt=0.5, fine_factor=5, pert=1e-7, seed=0):
    """Per-window truth horizons in LT (see module docstring); cached. Starts at the last washout row."""
    path = store.root / f"window_horizons_{split}.npz"
    if path.exists():
        return dict(np.load(path))
    from Kuramoto_Sivashinsky.solver.KS_solver_currentBest import KS
    ksc = store.cfg["ks"]
    DT, nl, nw, H = ksc["dt"], store.n_lyap, store.n_wash, store.horizon(split)
    phys, wins, sig = store.phys(split), store.windows(split), store.meta["sigma_u"]
    n_grid = int(round(H * DT / grid_dt))
    U0 = np.stack([np.asarray(phys[w["traj"], w["start"] + nw - 1], np.float64) for w in wins])
    step = int(round(grid_dt / DT))
    stored = np.stack([np.asarray(phys[w["traj"], w["start"] + nw - 1 + step: w["start"] + nw - 1 + H + 1: step],
                                  np.float64) for w in wins])[:, :n_grid]

    def integrate(U, dt):
        ks = KS(L=ksc["L"], N=ksc["N"], dt=dt)
        sub = int(round(grid_dt / dt))
        v, out = fft(U, axis=-1), np.empty((U.shape[0], n_grid, U.shape[1]))
        for j in range(n_grid):
            for _ in range(sub):
                v = ks.etdrk4(v)
            out[:, j] = np.real(ifft(v, axis=-1))
        return out

    lt = grid_dt / (DT * nl)

    def horizon(A, B):
        e = np.sqrt(np.mean((A - B) ** 2, axis=-1)) / sig
        h = np.array([(np.argmax(r > 0.5) + 1) * lt if (r > 0.5).any() else n_grid * lt for r in e])
        return h, ~(e > 0.5).any(axis=1)

    sub = int(ksc.get("substeps", 1))             # the stored data were integrated with DT / sub
    fine = integrate(U0, DT / (sub * fine_factor))
    coarse = integrate(U0, DT / sub)
    noisy = integrate(U0 + pert * np.random.default_rng(seed).standard_normal(U0.shape), DT / sub)
    h_disc, c_disc = horizon(stored, fine)
    h_bfly, c_bfly = horizon(coarse, noisy)
    out = {"window_id": np.array([w["id"] for w in wins]), "discretisation": h_disc, "discretisation_censored": c_disc,
           "butterfly": h_bfly, "butterfly_censored": c_bfly, "horizon_lt": np.float64(n_grid * lt)}
    np.savez(path, **out)
    return out
