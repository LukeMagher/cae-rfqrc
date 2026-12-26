"""Lyapunov spectrum of the KS dynamics seen through a CAE latent space, with exact derivatives (Fig. 5b of the paper
and Table S2 of its Supplemental Material).

Benettin on the latent map z -> E(Phi_T(u + dU)) along a true KS trajectory u (the pipeline's reference trajectory):
float64 CAE, decoder / encoder Jacobians by torch.func.jvp, physical tangents propagated by central differences in the
float64 ETDRK4 solver (each tangent scaled to eps * ||u||), re-orthonormalised every T time units.
  X    as above
  XM   physical tangents projected to zero spatial mean before propagation
  R    the pipeline's float32 finite-difference routine (CAE/neuralnetwork/latent_lyapunov.py), for comparison

    python analysis/latent_lyapunov_exact.py --L 10 [--variant X --T 20 --eps 1e-6]
    -> data/analysis/latent_les/L10_X_T20_eps1e-06.json (+ .npz with the per-step logs)
"""
import argparse
import copy
import json
import time

import numpy as np
import torch

from common import config, out_path, store
from pipeline.data import split_seeds
from pipeline.lyapunov import kaplan_yorke


def block_ci(logs, T, n_batches=10):
    """Batch-means 95% CI half-width of every exponent."""
    b = np.array_split(logs, n_batches)
    means = np.array([x.sum(0) / (len(x) * T) for x in b])
    return 1.96 * means.std(0, ddof=1) / np.sqrt(n_batches)


def record(L, variant, T, eps, n_steps, m, logs, stored, seconds):
    """Content of the JSON file of one calculation. The record holds the latent exponents and the auxiliary latent
    reference of the cache (latent_les.npz). It holds no spectrum of the KS equation: the reference spectrum with fixed
    mean is the file ks_les_fixed_mean.npz of the cache, which analysis/make_figures.py reads."""
    les = logs.sum(0) / (len(logs) * T)
    return {"L": L, "variant": variant, "T": T, "eps": eps, "n_steps": n_steps, "m": m,
            "les": les.tolist(), "ci95": block_ci(logs, T).tolist(), "ky": float(kaplan_yorke(les)),
            "stored_reference": np.asarray(stored).tolist(), "stored_ky": float(kaplan_yorke(stored)),
            "seconds": seconds}


def run_exact(ks, cae, maxnorm, L, m, T, n_steps, eps, zero_mean, log_every=200):
    cae64 = copy.deepcopy(cae).double().eval()
    for p in cae64.parameters():
        p.requires_grad_(False)

    def D(z):
        return cae64.decoder(z[None])[0, 0] * maxnorm

    def E(u):
        return cae64.encoder((u / maxnorm)[None, None])[0]

    jvp_D = torch.func.vmap(lambda z, v: torch.func.jvp(D, (z,), (v,))[1], in_dims=(None, 0))
    jvp_E = torch.func.vmap(lambda u, v: torch.func.jvp(E, (u,), (v,))[1], in_dims=(None, 0))

    n_sub = int(round(T / ks.dt))
    u = ks.u.copy()
    Q = np.eye(L)[:, :m]
    logs = np.zeros((n_steps, m))
    t0 = time.perf_counter()
    for j in range(n_steps):
        z = E(torch.from_numpy(u))
        dU = jvp_D(z, torch.from_numpy(Q.T.copy())).numpy()               # (m, N) physical tangents
        if zero_mean:
            dU = dU - dU.mean(axis=1, keepdims=True)
        c = eps * np.linalg.norm(u) / np.maximum(np.linalg.norm(dU, axis=1), 1e-300)
        ev = ks.evolve_batch(np.vstack([u[None], u[None] + c[:, None] * dU, u[None] - c[:, None] * dU]), n_sub)
        u_next = ev[0]
        dU_T = (ev[1:m + 1] - ev[m + 1:]) / (2 * c[:, None])
        if zero_mean:
            dU_T = dU_T - dU_T.mean(axis=1, keepdims=True)
        V = jvp_E(torch.from_numpy(u_next), torch.from_numpy(dU_T)).numpy().T   # (L, m)
        Qn, R = np.linalg.qr(V)
        Q, logs[j] = Qn * np.sign(np.diag(R)), np.log(np.abs(np.diag(R)))
        u = u_next
        if (j + 1) % log_every == 0:
            print(f"  step {j + 1}/{n_steps} ({time.perf_counter() - t0:.0f}s): "
                  f"{np.round(logs[:j + 1].sum(0)[:8] / ((j + 1) * T), 4)}", flush=True)
    return logs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, required=True)
    ap.add_argument("--variant", choices=["R", "X", "XM"], default="X")
    ap.add_argument("--T", type=float, default=20.0)
    ap.add_argument("--eps", type=float, default=1e-6)
    ap.add_argument("--steps", type=int, default=None, help="re-orthonormalisations (default 20000 time units / T)")
    a = ap.parse_args()
    torch.set_num_threads(2)
    cfg = config("paper")
    st = store("paper")
    latent = st.latent(a.L)
    r = cfg["references"]["latent_les"]
    m = min(r["m_max"], a.L)
    seed = split_seeds(cfg["data"]["master_seed"], "latent_le", 1)[0]
    ks = st.ks(seed)
    n_steps = a.steps or int(round(20000 / a.T))
    t0 = time.perf_counter()
    print(f"L{a.L} {a.variant} T {a.T} eps {a.eps}: warm-up {r['tau']} time units, {n_steps} steps", flush=True)
    if a.variant == "R":
        from CAE.neuralnetwork.latent_lyapunov import compute_latent_lyapunov_exponents
        _, logs = compute_latent_lyapunov_exponents(ks, latent.cae, torch.device("cpu"), latent.maxnorm, a.L, m=m,
                                                    tau=r["tau"], T=a.T, N_steps=n_steps, epsilon=a.eps,
                                                    verbose=False, return_history=True)
    else:
        ks.simulate(duration=r["tau"], store_every=int(r["tau"] / ks.dt) + 1)
        logs = run_exact(ks, latent.cae, float(latent.maxnorm), a.L, m, a.T, n_steps, a.eps, a.variant == "XM")
    stored = np.load(latent.dir / "latent_les.npz")["les"]
    out = record(a.L, a.variant, a.T, a.eps, n_steps, m, logs, stored, time.perf_counter() - t0)
    les = np.asarray(out["les"])
    stem = f"L{a.L}_{a.variant}_T{a.T:g}_eps{a.eps:g}"
    np.savez(out_path("latent_les", f"{stem}.npz"), logs=logs)
    out_path("latent_les", f"{stem}.json").write_text(json.dumps(out, indent=1))
    print(f"done in {out['seconds']:.0f}s: les {np.round(les[:8], 4)}, KY {out['ky']:.3f}", flush=True)


if __name__ == "__main__":
    main()
