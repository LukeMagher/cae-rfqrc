"""Gate sequences of the reservoirs used in the paper, as Qiskit circuits (no measurement).

    110  Sim et al. (2019) circuit 11 (5 layers)
    130  Sim et al. (2019) circuit 13 (CRZ, 4 layers)
    140  Sim et al. (2019) circuit 14 (CRX, 4 layers)
    200  GHZ-prepared circuit (adapted from Connerty, LaBorde & Evans, arXiv:2607.06500)
    201  the same blocks without state preparation;  202  with a random low-depth preparation

Every Sim et al. reservoir encodes the latent input as Hadamard -> FullyEnt(x) -> FullyEnt(x), then applies a fixed
block with random angles alpha. Further feature maps (input-scale variants of C14, Legendre baselines) are in
QRC.archs.

How the circuits are defined and evaluated
------------------------------------------
``reservoir_circuit(dim, qubits, config)`` returns a parametrised ``qiskit.QuantumCircuit``. Every rotation angle is
one entry of the parameter vector ``theta``. ``reservoir_angles(u, alpha, qubits, config)`` returns the values of
``theta`` for the latent input ``u`` and the fixed random parameters ``alpha``; it is written in JAX, so that the
executor in QRC.fast_sim can jit, vmap and differentiate the probabilities with respect to ``u``. For the Sim et al.
circuits, theta = (u, alpha); for the GHZ-prepared circuits, the angles are affine in u (see below).

``qiskit_probs`` evaluates the same circuit with Qiskit's exact statevector (``qiskit.quantum_info.Statevector``);
it is the reference against which QRC.fast_sim is checked (tests/test_quick.py).

Qubit order: the probabilities are ordered with qubit 0 as the most significant bit of the basis-state index, as in
the runs of the paper. Qiskit orders qubit 0 as the least significant bit, so ``qiskit_probs`` reverses the bits.
"""
import math
from itertools import combinations

import numpy as np
from jax import numpy as jnp
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector


def n_div_gcd(n_wires):
    """Number of controlled gates in the range-3 block of C13/C14: n / gcd(n, 3)."""
    return n_wires // math.gcd(n_wires, 3)


def _split(params, layers):
    """Split a list of parameters into ``layers`` consecutive parts, as numpy.array_split does."""
    idx = np.array_split(np.arange(len(params)), layers)
    return [[params[i] for i in part] for part in idx]


# ---------------------------------------------------------------------------
# Encoding and Sim et al. (2019) circuits 11, 13 and 14
# ---------------------------------------------------------------------------
def circuit_hadamard(qc, dim, qubits):
    """Hadamard on the first min(dim, qubits) qubits."""
    for i in range(min(dim, qubits)):
        qc.h(i)


def circuit_FullyEnt(qc, x, n_wires):
    """Angle encoding: RY(x_j) on qubit j, a CNOT between every pair of qubits, then RY(x_j) on qubit j mod n for the
    inputs beyond the first n (dim > qubits)."""
    for j, param in enumerate(x):
        if j < n_wires:
            qc.ry(param, j % n_wires)
    for a, b in combinations(range(n_wires), 2):
        qc.cx(a, b)
    for j, param in enumerate(x):
        if j >= n_wires:
            qc.ry(param, j % n_wires)
    qc.barrier()


def circuit_block_1314(qc, data, n_wires, n_div_gcd, control_gate):
    """One C13/C14 layer = circuit-block(r=1) + circuit-block(r=3), Schuld et al. (2020).

    A block of range r applies RY on every qubit, then controlled rotations with control ``(j*r) % n`` and target
    ``(j*r - r) % n`` for j = n/gcd(n,r), ..., 1. Uses 3n + n/gcd(n,3) angles. ``control_gate`` is 'crz' (C13) or
    'crx' (C14).
    """
    if n_wires < 4:
        # n = 3: the range-3 gates would have control == target; Sim et al. use n >= 4
        raise ValueError("C13/C14 need at least 4 qubits")
    needed = 3 * n_wires + n_div_gcd
    if len(data) < needed:
        raise ValueError(f"C13/C14 layer needs {needed} angles, got {len(data)}")
    cgate = getattr(qc, control_gate)
    # Block 1 (range 1)
    for wire_index in range(n_wires):
        qc.ry(data[wire_index], wire_index)
    param_offset = n_wires
    cgate(data[param_offset], 0, n_wires - 1)
    for i, j in enumerate(reversed(range(n_wires))):
        control = j
        if control == 0:
            break
        target = (j - 1) % (n_wires - 1)
        cgate(data[param_offset + i + 1], control, target)
    qc.barrier()
    # Block 2 (range 3)
    for wire_index in range(n_wires):
        qc.ry(data[2 * n_wires + wire_index], wire_index)
    r = 3
    param_offset = 3 * n_wires
    for i, j in enumerate(reversed(range(1, n_div_gcd + 1))):
        cgate(data[param_offset + i], (j * r) % n_wires, (j * r - r) % n_wires)
    qc.barrier()


def circuit_11_unit(qc, data, n_wires):
    """One C11 layer: RY RZ on every qubit, CNOTs (even, even+1), RY RZ on the inner qubits, CNOTs (odd, odd+1).
    Uses 4 * n_wires angles (the inner-qubit slots of the first and last qubit are unused)."""
    channel_num = min(len(data), n_wires)
    for w in range(channel_num):
        qc.ry(data[w], w)
        qc.rz(data[w + channel_num], w)
    for w in range(channel_num):
        if w % 2 == 0 and w < channel_num - 1:
            qc.cx(w, w + 1)
    for w in range(channel_num):
        if w != 0 and w != channel_num - 1:
            qc.ry(data[w + 2 * channel_num], w)
            qc.rz(data[w + 3 * channel_num], w)
    for w in range(channel_num):
        if w % 2 != 0 and w < channel_num - 1:
            qc.cx(w, w + 1)
    qc.barrier()


DEFAULT_LAYERS = {110: 5, 130: 4, 140: 4, 200: 3, 201: 3, 202: 3}


# ---------------------------------------------------------------------------
# GHZ-prepared reservoirs, recurrence-free, adapted from Connerty, LaBorde & Evans (arXiv:2607.06500).
#
#   200  GHZ state preparation, then n_c re-uploading blocks
#   201  the same blocks from |0...0> (isolates the GHZ preparation)
#   202  a fixed random low-depth state preparation instead of GHZ
#
# The circuit is applied to |0...0> at every time step and all 2^q basis-state probabilities are read out exactly
# (statevector, no shots); memory comes from the leaky average, as for C11/C13/C14.
#
# Re-uploading block (n_c = 3 repeats), data entering every gate affinely:
#   * every qubit j gets three Euler rotations R(Theta) = Rz(T1) Rx(T2) Rz(T3), Theta_{j,k,:} =
#     x . W_in[:, j, k, :] + W_bias[j, k, :]           (k = 1, 2, 3)
#   * qubits are paired (0,1), (2,3), ...; each pair gets CRY(phi_1) between the 1st and 2nd Euler rotation and
#     CRX(phi_2) between the 2nd and 3rd, phi = x . W_in_hidden + W_hidden (with an odd qubit count the last qubit
#     gets only its rotations);
#   * a cascaded CRZ(psi_i) on adjacent qubits (i, i+1), psi = x . W_in_entangle + W_entangle.
# Weights are drawn independently for every gate of every block, with C = d n_c; W_in ~ U(-pi/C, pi/C); W_bias,
# W_hidden, W_entangle ~ U(-pi/(2 n_c), pi/(2 n_c)); W_in_hidden, W_in_entangle ~ U(0, pi/C). GHZ preparation: H on
# qubit 0, CNOT(i, i+1) cascade. Random preparation (202): two brickwork layers of Rz Ry Rz rotations with angles
# U(0, 2 pi) followed by CNOTs on (even, odd) then (odd, even) pairs.
# ---------------------------------------------------------------------------
METROLOGY_CONFIGS = (200, 201, 202)
_RAND_PREP_LAYERS = 2


def _metrology_shapes(qubits, dim, n_c, config):
    P = qubits // 2
    block = [("W_in", (dim, qubits, 3, 3)), ("W_bias", (qubits, 3, 3)),
             ("W_in_hidden", (dim, P, 2)), ("W_hidden", (P, 2)),
             ("W_in_entangle", (dim, qubits - 1)), ("W_entangle", (qubits - 1,))]
    shapes = [(f"b{b}_{name}", shp) for b in range(n_c) for name, shp in block]
    if config == 202:
        shapes.append(("prep", (_RAND_PREP_LAYERS, qubits, 3)))
    return shapes


def metrology_alpha(seed, qubits, dim, n_c=3, config=200):
    """Fixed random weights of the GHZ-prepared reservoirs (flat).
    200, 201 and 202 with the same seed share every block weight (paired ablation)."""
    rng = np.random.RandomState(seed)
    C = dim * n_c
    parts = []
    for name, shp in _metrology_shapes(qubits, dim, n_c, 200):
        kind = name.split("_", 1)[1]
        if kind == "W_in":
            parts.append(rng.uniform(-np.pi / C, np.pi / C, size=shp))
        elif kind in ("W_in_hidden", "W_in_entangle"):
            parts.append(rng.uniform(0.0, np.pi / C, size=shp))
        else:
            parts.append(rng.uniform(-np.pi / (2 * n_c), np.pi / (2 * n_c), size=shp))
    if config == 202:
        parts.append(np.random.RandomState([int(seed) % 2**32, 202]).uniform(0, 2 * np.pi,
                                                                            size=(_RAND_PREP_LAYERS, qubits, 3)))
    return np.concatenate([np.ravel(p) for p in parts])


def _unflatten(alpha, shapes):
    out, i = {}, 0
    for name, shp in shapes:
        n = int(np.prod(shp))
        out[name] = jnp.reshape(alpha[i:i + n], shp)
        i += n
    return out


def _metrology_layout(qubits, n_c, config):
    """Positions in theta of the angles of each block (Theta (q,3,3), phi (P,2), psi (q-1,)) and of the preparation."""
    P = qubits // 2
    sizes = (9 * qubits, 2 * P, qubits - 1)
    blocks, off = [], 0
    for _ in range(n_c):
        blocks.append((off, off + sizes[0], off + sizes[0] + sizes[1]))
        off += sum(sizes)
    prep = off if config == 202 else None
    return blocks, prep


def _euler(qc, th, base, wire):
    """R = Rz(T1) Rx(T2) Rz(T3) as a gate sequence (rightmost acts first); T_m = th[base + m]."""
    qc.rz(th[base + 2], wire)
    qc.rx(th[base + 1], wire)
    qc.rz(th[base + 0], wire)


def ghz_preparation(qc, qubits):
    qc.h(0)
    for i in range(qubits - 1):
        qc.cx(i, i + 1)


def random_preparation(qc, th, off, qubits):
    for layer in range(_RAND_PREP_LAYERS):
        for j in range(qubits):
            base = off + (layer * qubits + j) * 3
            qc.rz(th[base + 0], j)
            qc.ry(th[base + 1], j)
            qc.rz(th[base + 2], j)
        for start in (0, 1):
            for i in range(start, qubits - 1, 2):
                qc.cx(i, i + 1)


def metrology_block(qc, th, offsets, qubits):
    """One re-uploading block; the angles Theta, phi and psi are read from theta at ``offsets``."""
    o_T, o_phi, o_psi = offsets
    P = qubits // 2
    for k in range(3):
        for j in range(qubits):
            _euler(qc, th, o_T + (j * 3 + k) * 3, j)
        if k < 2:
            for p in range(P):
                (qc.cry if k == 0 else qc.crx)(th[o_phi + p * 2 + k], 2 * p, 2 * p + 1)
    for i in range(qubits - 1):
        qc.crz(th[o_psi + i], i, i + 1)


def metrology_angles(x, alpha, qubits, config, n_c):
    """theta of the GHZ-prepared reservoirs (list of scalars): the affine angles of every block, then the preparation
    angles (202), in the layout of ``_metrology_layout``."""
    x = jnp.asarray(x)
    w = _unflatten(alpha, _metrology_shapes(qubits, x.shape[0], n_c, config))
    P = qubits // 2
    theta = []
    for b in range(n_c):
        Theta = jnp.tensordot(x, w[f"b{b}_W_in"], axes=(0, 0)) + w[f"b{b}_W_bias"]            # (q, 3, 3)
        phi = jnp.tensordot(x, w[f"b{b}_W_in_hidden"], axes=(0, 0)) + w[f"b{b}_W_hidden"]      # (P, 2)
        psi = jnp.tensordot(x, w[f"b{b}_W_in_entangle"], axes=(0, 0)) + w[f"b{b}_W_entangle"]  # (q-1,)
        theta += [Theta[j, k][m] for j in range(qubits) for k in range(3) for m in range(3)]
        theta += [phi[p, k] for p in range(P) for k in range(2)]
        theta += [psi[i] for i in range(qubits - 1)]
    if config == 202:
        prep = w["prep"]
        theta += [prep[layer, j, m] for layer in range(_RAND_PREP_LAYERS) for j in range(qubits) for m in range(3)]
    return theta


# ---------------------------------------------------------------------------
# Fixed random parameters
# ---------------------------------------------------------------------------
def generate_alpha(config, qubits, layers=None, dim=None, seed=0, alpha_range=4 * np.pi):
    """Fixed random circuit parameters: U(0, alpha_range) angles for the Sim et al. circuits, the weight
    initialization above for the GHZ-prepared reservoirs."""
    from QRC import archs
    if archs.is_arch(config):
        return archs.generate_alpha(config, qubits, dim, seed)
    if layers is None:
        layers = DEFAULT_LAYERS.get(config, 5)
    if config in METROLOGY_CONFIGS:
        if dim is None:
            raise ValueError("GHZ-prepared reservoirs need the input dimension")
        return metrology_alpha(seed, qubits, dim, layers, config)
    return np.random.RandomState(seed).uniform(0, alpha_range, size=alpha_size(config, qubits, layers))


def alpha_size(config, qubits, layers=None, dim=None):
    """Number of fixed random parameters alpha (the GHZ-prepared reservoirs also need the input dimension ``dim``)."""
    from QRC import archs
    if archs.is_arch(config):
        return archs.alpha_size(config, qubits, dim)
    if layers is None:
        layers = DEFAULT_LAYERS.get(config, 5)
    if config in METROLOGY_CONFIGS:
        if dim is None:
            raise ValueError("GHZ-prepared reservoirs need the input dimension")
        return int(sum(np.prod(shp) for _, shp in _metrology_shapes(qubits, dim, layers, config)))
    block = 3 * qubits + n_div_gcd(qubits)          # one C13/C14 layer (Sim et al. Table I)
    sizes = {
        110: 4 * qubits * layers,                     # circuit_11 unit takes 4q angles
        130: layers * block, 140: layers * block,
    }
    if config not in sizes:
        raise ValueError(f"Unknown circuit config {config}")
    return sizes[config]


def _flat(alpha):
    if isinstance(alpha, (list, tuple)):
        return jnp.concatenate([jnp.ravel(jnp.asarray(a)) for a in alpha])
    return alpha


# ---------------------------------------------------------------------------
# Circuits and their angles
# ---------------------------------------------------------------------------
def n_angles(dim, qubits, config, layers=None):
    """Length of theta."""
    if layers is None:
        layers = DEFAULT_LAYERS.get(config, 5)
    if config in METROLOGY_CONFIGS:
        n = layers * (9 * qubits + 2 * (qubits // 2) + qubits - 1)
        return n + (_RAND_PREP_LAYERS * qubits * 3 if config == 202 else 0)
    return dim + alpha_size(config, qubits, layers)


def reservoir_circuit(dim, qubits, config, layers=None):
    """Parametrised Qiskit circuit of reservoir ``config`` for an input of ``dim`` latent variables (no measurement).

    110/130/140 encode as Hadamard -> FullyEnt(x) x2, then apply a fixed parametrised block. The input occupies
    theta[:dim] and the block angles alpha occupy theta[dim:].
    """
    if layers is None:
        layers = DEFAULT_LAYERS.get(config, 5)
    th = ParameterVector("theta", n_angles(dim, qubits, config, layers))
    qc = QuantumCircuit(qubits, name=f"reservoir_{config}")
    if config in METROLOGY_CONFIGS:
        blocks, prep = _metrology_layout(qubits, layers, config)
        if config == 200:
            ghz_preparation(qc, qubits)
        elif config == 202:
            random_preparation(qc, th, prep, qubits)
        for offsets in blocks:
            metrology_block(qc, th, offsets, qubits)
        return qc
    x, alpha = list(th[:dim]), list(th[dim:])
    circuit_hadamard(qc, dim, qubits)
    circuit_FullyEnt(qc, x, qubits)
    circuit_FullyEnt(qc, x, qubits)
    if config == 110:
        for part in _split(alpha, layers):
            circuit_11_unit(qc, part, qubits)
    elif config in (130, 140):
        ndg = n_div_gcd(qubits)
        for part in _split(alpha, layers):
            circuit_block_1314(qc, part, qubits, ndg, "crz" if config == 130 else "crx")
    else:
        raise ValueError(f"Unknown circuit config {config}")
    return qc


def sim_angles(u, alpha, layers):
    """theta of the Sim et al. circuits (list of scalars): the inputs u_j, then the block angles alpha, layer by layer.
    The scalars are taken from u and from the layers of alpha, so that the compiled JAX program is the same as when
    each gate reads its angle directly."""
    theta = [param for param in u]
    for part in jnp.array_split(alpha, layers):
        theta += [part[i] for i in range(part.shape[0])]
    return theta


def reservoir_angles(u, alpha, qubits, config, layers=None):
    """Values of theta for the input ``u`` and the fixed parameters ``alpha``: a list of JAX scalars, theta[k] being
    the angle of the gates that carry the Qiskit parameter theta[k]."""
    if layers is None:
        layers = DEFAULT_LAYERS.get(config, 5)
    alpha = _flat(alpha)
    if config in METROLOGY_CONFIGS:
        return metrology_angles(u, alpha, qubits, config, layers)
    return sim_angles(u, alpha, layers)


def qiskit_probs(qc, theta):
    """Exact probabilities of the bound circuit with qiskit.quantum_info.Statevector, ordered with qubit 0 as the most
    significant bit (the convention of QRC.fast_sim)."""
    from qiskit.quantum_info import Statevector
    theta = np.asarray(theta, dtype=np.float64)
    bound = qc.assign_parameters({p: theta[p.index] for p in qc.parameters})   # some C11 slots are unused
    return Statevector(bound.reverse_bits()).probabilities()
