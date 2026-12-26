"""Lean JAX statevector executor for the reservoir circuits.

The gate *sequence* comes from the parametrised Qiskit circuit of ``QRC.unitary.reservoir_circuit``, so the circuits
are defined only once; the gate angles come from ``QRC.unitary.reservoir_angles`` (JAX). This module *executes* the
gate list in JAX, so that the probabilities can be jitted, vmapped and differentiated with respect to the input:

* single-qubit and controlled single-qubit gates are applied with reshape + strided slices +
  elementwise arithmetic (no einsum/transposes), which XLA fuses into one pass per gate;
* every run of consecutive CNOTs (e.g. the q(q-1)/2 CNOTs of ``circuit_FullyEnt``) is merged into
  a single precomputed basis-state permutation (one gather instead of q(q-1)/2 passes);
* runs of consecutive CZ gates become one diagonal sign vector.

Ordering convention: qubit 0 is the most significant bit of the basis-state index (Qiskit uses the reverse order;
``QRC.unitary.qiskit_probs`` converts). Checked against qiskit.quantum_info.Statevector in tests/test_quick.py.
"""
import numpy as np
import jax
import jax.numpy as jnp

from QRC.unitary import reservoir_circuit, reservoir_angles

_SKIP = {"barrier", "id"}
# Qiskit gate name -> name used by the executor
_NAMES = {"h": "Hadamard", "x": "PauliX", "rx": "RX", "ry": "RY", "rz": "RZ", "cx": "CNOT", "cz": "CZ",
          "crx": "CRX", "cry": "CRY", "crz": "CRZ"}


def _rot_matrix(name, theta):
    c, s = jnp.cos(theta / 2), jnp.sin(theta / 2)
    if name in ("RY", "CRY"):
        return ((c, -s), (s, c))
    if name in ("RX", "CRX"):
        return ((c, -1j * s), (-1j * s, c))
    if name in ("RZ", "CRZ"):
        e = jnp.exp(-0.5j * theta)
        return ((e, 0.0), (0.0, jnp.conj(e)))
    raise KeyError(name)


_H = ((2 ** -0.5, 2 ** -0.5), (2 ** -0.5, -(2 ** -0.5)))
_X = ((0.0, 1.0), (1.0, 0.0))


def _apply_1q(psi, m, w, q):
    s = psi.reshape(2 ** w, 2, 2 ** (q - w - 1))
    a0, a1 = s[:, 0], s[:, 1]
    return jnp.stack((m[0][0] * a0 + m[0][1] * a1, m[1][0] * a0 + m[1][1] * a1), axis=1).reshape(-1)


def _apply_c1q(psi, m, c, t, q):
    """Controlled 2x2 gate m: control wire c (on |1>), target wire t."""
    lo, hi = min(c, t), max(c, t)
    s = psi.reshape(2 ** lo, 2, 2 ** (hi - lo - 1), 2, 2 ** (q - hi - 1))
    # axis 1 is wire lo, axis 3 is wire hi
    if c == lo:
        on = s[:, 1]                          # (A, B, 2, D), target axis 2
        a0, a1 = on[:, :, 0], on[:, :, 1]
        on = jnp.stack((m[0][0] * a0 + m[0][1] * a1, m[1][0] * a0 + m[1][1] * a1), axis=2)
        s = jnp.stack((s[:, 0], on), axis=1)
    else:
        on = s[:, :, :, 1]                    # (A, 2, B, D), target axis 1
        a0, a1 = on[:, 0], on[:, 1]
        on = jnp.stack((m[0][0] * a0 + m[0][1] * a1, m[1][0] * a0 + m[1][1] * a1), axis=1)
        s = jnp.stack((s[:, :, :, 0], on), axis=3)
    return s.reshape(-1)


def _cnot_permutation(pairs, q):
    """Gather index g with new_psi = psi[g] for the product of CNOTs in ``pairs`` (applied in order)."""
    idx = np.arange(2 ** q)
    g = idx.copy()
    for c, t in pairs:                        # new[i] = old[f^-1(i)]; CNOT is an involution
        cb, tb = 1 << (q - 1 - c), 1 << (q - 1 - t)
        src = np.where(idx & cb, idx ^ tb, idx)
        g = g[src]
    return g                                  # numpy: becomes a constant in every trace


def _cz_signs(pairs, q):
    idx = np.arange(2 ** q)
    sign = np.ones(2 ** q)
    for a, b in pairs:
        ab, bb = 1 << (q - 1 - a), 1 << (q - 1 - b)
        sign = np.where(((idx & ab) != 0) & ((idx & bb) != 0), -sign, sign)
    return sign


def circuit_ops(qc):
    """Gate list (name, qubits, index in theta or None) of a parametrised Qiskit circuit; barriers are skipped.
    Every gate angle must be one element of a single ParameterVector (theta)."""
    ops = []
    for inst in qc.data:
        name = inst.operation.name
        if name in _SKIP:
            continue
        if name not in _NAMES:
            raise NotImplementedError(f"fast_sim: gate {name} not supported")
        wires = tuple(qc.find_bit(b).index for b in inst.qubits)
        params = inst.operation.params
        k = None
        if params:
            (p,) = params
            k = int(p.index)                   # a bare ParameterVectorElement, never an expression
        ops.append((_NAMES[name], wires, k))
    return ops


def make_state_fn(qubits, config, layers):
    """state(alpha, u) -> (2^qubits,) complex128 statevector, pure JAX (jit/vmap/jvp friendly).
    The Qiskit circuit is built once per input dimension (the shape of u is static under jit)."""
    q = qubits
    ops_cache, perm_cache, sign_cache = {}, {}, {}

    def state(alpha, u):
        dim = int(np.shape(u)[0])
        if dim not in ops_cache:
            ops_cache[dim] = circuit_ops(reservoir_circuit(dim, q, config, layers))
        theta = reservoir_angles(u, alpha, q, config, layers)
        psi = jnp.zeros(2 ** q, dtype=jnp.complex128).at[0].set(1.0)
        return execute_ops(psi, ops_cache[dim], theta, q, perm_cache, sign_cache)

    return state


def execute_ops(psi, ops, theta, q, perm_cache=None, sign_cache=None):
    """Apply the gate list ``ops`` (from ``circuit_ops``) with angles ``theta`` to the statevector psi (see the module
    docstring)."""
    perm_cache = {} if perm_cache is None else perm_cache
    sign_cache = {} if sign_cache is None else sign_cache
    i = 0
    while i < len(ops):
        name, w, k = ops[i]
        if name in ("CNOT", "CZ"):
            j = i
            while j < len(ops) and ops[j][0] == name:
                j += 1
            pairs = tuple(o[1] for o in ops[i:j])
            if name == "CNOT":
                if pairs not in perm_cache:
                    perm_cache[pairs] = _cnot_permutation(pairs, q)
                psi = psi[perm_cache[pairs]]
            else:
                if pairs not in sign_cache:
                    sign_cache[pairs] = _cz_signs(pairs, q)
                psi = psi * sign_cache[pairs]
            i = j
            continue
        if name == "Hadamard":
            psi = _apply_1q(psi, _H, w[0], q)
        elif name == "PauliX":
            psi = _apply_1q(psi, _X, w[0], q)
        elif name in ("RX", "RY", "RZ"):
            psi = _apply_1q(psi, _rot_matrix(name, theta[k]), w[0], q)
        elif name in ("CRX", "CRY", "CRZ"):
            psi = _apply_c1q(psi, _rot_matrix(name, theta[k]), w[0], w[1], q)
        else:
            raise NotImplementedError(f"fast_sim: gate {name} not supported")
        i += 1
    return psi



def make_probs_fn(qubits, config, layers):
    """probs(alpha, u) -> (2^qubits,) basis-state probabilities, pure JAX (jit/vmap/jvp friendly).
    Configs registered in QRC.archs return their own feature vector."""
    from QRC import archs
    if archs.is_arch(config):
        return archs.make_features_fn(qubits, config)
    state = make_state_fn(qubits, config, layers)

    def probs(alpha, u):
        psi = state(alpha, u)
        return jnp.real(psi * jnp.conj(psi))

    return probs
