"""Feature maps registered by id (>= 3000) next to the circuits of QRC.unitary, run through the same pipeline
(leaky state, ridge readout, validation, gated test) as C11/C13/C14.

  3100, 3140-3144  C14 (config 140) with the input bandwidth scaled: the circuit encodes s * u, i.e. angles in
                   [0, s] instead of [0, 1]. The C14 block angles are drawn exactly as config 140 draws them for the same
                   seed (alpha-seed family 140), so these maps are paired with config 140.
  3201-3209        classical baseline: tensor-product Legendre polynomials of total degree <= n (id = 3200 + n) in
                   x = 2u - 1, C(L + n, n) features. The task's qubit count is nominal.

Dispatched from unitary.alpha_size / generate_alpha, fast_sim.make_probs_fn, qrc_SGD_new (feature count) and
pipeline.runner (alpha-seed family, feature count).
"""
from math import comb

import numpy as np
import jax.numpy as jnp

C14_LAYERS = 4

# input scale s of the C14 variants
INPUT_SCALE = {3140: 0.25, 3100: 0.5, 3143: 1.25, 3141: 1.5, 3142: 2.0, 3144: 2.5}
LEGENDRE = {3200 + n: n for n in range(1, 10)}


def is_arch(config):
    return int(config) in INPUT_SCALE or int(config) in LEGENDRE


def spec(config):
    c = int(config)
    if c in LEGENDRE:
        return {"name": f"legendre-deg{LEGENDRE[c]}", "classical": True, "deg": LEGENDRE[c], "family": 3200}
    s = INPUT_SCALE[c]
    return {"name": f"base-c14-sc{s:g}".replace(".", ""), "classical": False, "sc": s, "family": 140}


def name(config):
    return spec(config)["name"]


def family(config):
    """alpha-seed family (pipeline.runner.alpha_seed): the C14 variants share their block angles with config 140."""
    return spec(config)["family"]


def n_features(config, qubits, dim):
    s = spec(config)
    return comb(int(dim) + s["deg"], s["deg"]) if s["classical"] else 2 ** qubits


def _c14_size(q, layers=C14_LAYERS):
    return layers * (3 * q + q // np.gcd(q, 3))


def alpha_size(config, qubits, dim):
    return 1 if spec(config)["classical"] else _c14_size(qubits)


def generate_alpha(config, qubits, dim, seed):
    """C14 variants: the block angles are drawn as config 140 draws them (same seed -> same block)."""
    if spec(config)["classical"]:
        return np.zeros(1)
    return np.random.RandomState(seed).uniform(0, 4 * np.pi, size=_c14_size(qubits)).astype(np.float64)


def _legendre_exponents(d, n):
    """Exponent table (p, d) of all C(d + n, n) monomials of total degree <= n, ordered by (degree, tuple)."""
    def rec(k, budget):
        if k == d:
            yield ()
            return
        for e in range(budget + 1):
            for rest in rec(k + 1, budget - e):
                yield (e,) + rest
    exps = list(rec(0, n))
    return np.array(sorted(exps, key=lambda e: (sum(e), e)), dtype=np.int32)


def _legendre_features(n):
    cache = {}

    def features(alpha, u):
        d = u.shape[0]
        if d not in cache:
            cache[d] = _legendre_exponents(d, n)
        E = cache[d]
        x = 2.0 * u - 1.0
        P = [jnp.ones_like(x), x]
        for k in range(1, n):
            P.append(((2 * k + 1) * x * P[k] - k * P[k - 1]) / (k + 1))
        P = jnp.stack(P[:n + 1], axis=1)               # (d, n+1): P_k(x_j)
        return jnp.prod(P[jnp.arange(d)[None, :], E], axis=1)
    return features


def make_features_fn(qubits, config):
    """features(alpha, u) -> (n_features,) float64, pure JAX (jit / vmap / linearize friendly)."""
    s = spec(config)
    if s["classical"]:
        return _legendre_features(s["deg"])
    from QRC.fast_sim import circuit_ops, execute_ops
    from QRC.unitary import reservoir_circuit, sim_angles
    q, sc = qubits, s["sc"]
    ops_cache, caches = {}, ({}, {})

    def features(alpha, u):
        # C14 (config 140) on the scaled input s * u, with the C14 block angles alpha
        dim = int(np.shape(u)[0])
        if dim not in ops_cache:
            ops_cache[dim] = circuit_ops(reservoir_circuit(dim, q, 140, C14_LAYERS))
        theta = sim_angles(sc * u, alpha[:_c14_size(q)], C14_LAYERS)
        psi = jnp.zeros(2 ** q, dtype=jnp.complex128).at[0].set(1.0)
        psi = execute_ops(psi, ops_cache[dim], theta, q, *caches)
        return jnp.real(psi * jnp.conj(psi))

    return features
