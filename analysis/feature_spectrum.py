"""Eigen-spectrum of the centred feature covariance on KS latent inputs (L10): C14 at q10 / q12 vs Legendre degree 5
(Fig. 7a).

    python analysis/feature_spectrum.py     -> data/analysis/feature_spectrum.npz

Inputs: ~20k training-split latents (4 trajectories, every 4th step after the washout), scaled to [0, 1] as in
training; the C14 reservoirs of the paper_v2 seed-0 tasks; Legendre total degree <= 5 (3003 features).
Eigenvalues of (1/n) Pc^T Pc, Pc = P - mean(P), normalised by the largest one; PR = participation ratio.
"""
import json

import numpy as np

from common import EXP, out_path, store
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_platform_name", "cpu")
from QRC.fast_sim import make_probs_fn  # noqa: E402


def spectrum(fn, alpha, U, bs=1024):
    f = jax.jit(jax.vmap(fn, in_axes=(None, 0)))
    P = np.concatenate([np.asarray(f(jnp.asarray(alpha), jnp.asarray(U[i:i + bs]))) for i in range(0, len(U), bs)])
    Pc = P - P.mean(0)
    ev = np.linalg.eigvalsh(Pc.T @ Pc / len(P))[::-1]
    return np.clip(ev / ev[0], 1e-300, None), float(ev.sum() ** 2 / (ev ** 2).sum())


def main():
    st = store("paper")
    L = 10
    U = st.latent(L).scaled("train")[:4, st.n_wash::4].reshape(-1, L)
    out = {"n_rows": len(U)}
    for q in (10, 12):
        tdir = EXP / f"paper_v2/tasks/A_L{L}_c140_q{q}_s0"
        alpha = np.load(tdir / "readouts.npz")["alpha"]
        layers = json.loads((tdir / "result.json").read_text())["rows"][0]["layers"]
        ev, pr = spectrum(make_probs_fn(q, 140, layers), alpha, U)
        out[f"c14_q{q}"], out[f"pr_c14_q{q}"] = ev, pr
        print(f"C14 q{q}: PR {pr:.2f}", flush=True)
    ev, pr = spectrum(make_probs_fn(10, 3205, 5), np.zeros(1), U)
    out["leg5"], out["pr_leg5"] = ev, pr
    print(f"Legendre deg 5: PR {pr:.2f}")
    np.savez(out_path("feature_spectrum.npz"), **out)


if __name__ == "__main__":
    main()
