"""Recurrence-free quantum echo state network (QESN), exact statevector simulation of Qiskit circuits in JAX.

Reservoir update (open loop):   x_t = (1 - eps) * x_{t-1} + eps * p(u_t),   p(u) = |<b|U(alpha) V(u)|0>|^2
Readout:                        y_t = x_t @ W   (ridge regression, no intercept)

Because p(u_t) does not depend on x_{t-1}, the circuit evaluations of an open-loop pass are
independent: they are batched with ``jax.vmap`` over chunks of time steps, and the cheap leaky
average is applied afterwards with a vector scan. The circuit outputs are also independent of the
leak rate, so one pass of circuit evaluations serves any number of leak rates.

Training never materialises the (T x 2^q) state matrix. It accumulates the normal equations
G = X^T X and B = X^T Y chunk by chunk and solves (G + beta I) W = B. This is what
``sklearn.linear_model.Ridge(solver='cholesky', fit_intercept=False)`` computes, in float64.

All jitted kernels take alpha, W and eps as *arguments*, so they compile once per
(qubits, config, layers, chunk/sequence length) and are reused across leak rates, betas and seeds.
"""
import functools
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg
import scipy.linalg.blas as _blas
import jax
from jax import numpy as jnp

from QRC.unitary import alpha_size, DEFAULT_LAYERS, METROLOGY_CONFIGS
from QRC.unitary import generate_alpha as _generate_alpha
from QRC.fast_sim import make_probs_fn

jax.config.update("jax_enable_x64", True)   # ridge with beta down to 1e-13 needs float64

DEFAULT_CHUNK_BYTES = 256 * 2**20  # target size of one (chunk x leak x 2^q) float64 state block


def _as_2d(U):
    """Accept series as (T, dim) or (1, T, dim)."""
    U = np.asarray(U)
    if U.ndim == 3:
        if U.shape[0] != 1:
            raise ValueError(f"expected a single series, got shape {U.shape}")
        U = U[0]
    return U


def _device(device):
    if device is None or not isinstance(device, str):
        return device if device is not None else jax.devices()[0]
    return jax.devices(device)[0]


def sub_batch_size(qubits, platform):
    """Statevectors evaluated per vmap call. CPU: ~4 MB of states (stays in cache; measured optimum).
    GPU: ~64 MB of states (large enough to saturate the GPU, small enough that the ~8 live
    intermediates of a batch fit next to the Gram matrices on an 8 GB card)."""
    budget = 4 * 2**20 if platform == "cpu" else 64 * 2**20
    return int(max(1, min(4096, budget // (16 * 2**qubits))))


GRAM_ON_DEVICE_MAX_BYTES = 2**30   # GPU: keep K Gram matrices on the device only if they fit in 1 GiB
# GPUs with full-rate fp64 (where an on-device float64 Gram beats the CPU's dsyrk). Consumer cards
# (GeForce/RTX, 1/32-1/64 fp64 rate) are not listed: measured on an RTX 2070, the device Gram made
# training no faster than the CPU, while circuits-on-GPU + dsyrk-on-host overlapped is ~2x faster.
FP64_STRONG_GPUS = ("A100", "H100", "H200", "H800", "A800", "V100", "A30", "B100", "B200", "GH200", "GB200", "P100", "MI2", "MI3")


@functools.lru_cache(maxsize=None)
def _kernels(qubits, config, layers, backend="fast", sub_batch=None):
    """Build (once per circuit) the jitted kernels. Cached so that QESN objects with the same
    circuit share compiled code; call ``clear_kernel_cache()`` when switching qubit count.

    backend: 'fast' executes the Qiskit circuit with the JAX executor QRC.fast_sim (the only backend; it is
    checked against qiskit.quantum_info.Statevector in tests/test_quick.py).
    sub_batch: if set, a chunk is evaluated as a sequential map over vmapped sub-batches of this
    size (keeps the batch of statevectors in cache on CPU); None = one vmap over the chunk (GPU)."""
    if backend == "fast":
        probs = make_probs_fn(qubits, config, layers)
    else:
        raise ValueError(f"unknown backend {backend}")

    vprobs = jax.vmap(probs, in_axes=(None, 0))

    def batched_probs(alpha, U):
        C = U.shape[0]
        if sub_batch is None or C <= sub_batch or C % sub_batch:
            return vprobs(alpha, U)
        P = jax.lax.map(lambda Ub: vprobs(alpha, Ub), U.reshape(C // sub_batch, sub_batch, U.shape[1]))
        return P.reshape(C, -1)

    def leak_scan(x0, P, eps, mask):
        # x0: (K, N), P: (C, N), eps: (K,), mask: (C,) -> states after each input (C, K, N)
        b = eps[:, None]
        a = 1.0 - b

        def body(x, pm):
            p, m = pm
            x_new = a * x + b * p[None, :]
            x_new = jnp.where(m, x_new, x)    # padded rows leave the state unchanged
            return x_new, x_new
        return jax.lax.scan(body, x0, (P, mask))

    @jax.jit
    def open_chunk(x, alpha, eps, U_c, mask):
        P = batched_probs(alpha, U_c)
        return leak_scan(x, P, eps, mask)

    @functools.partial(jax.jit, donate_argnums=(1, 2, 3))
    def train_chunk(x, G, B, S, alpha, eps, U_c, Y_c, mask):
        P = batched_probs(alpha, U_c)
        x, X = leak_scan(x, P, eps, mask)
        X = X * mask[:, None, None].astype(X.dtype)
        G = G + jnp.einsum("cki,ckj->kij", X, X)
        B = B + jnp.einsum("cki,co->kio", X, Y_c)
        S = S + X.sum(axis=0)
        return x, G, B, S

    @jax.jit
    def states_chunk(x, alpha, eps, U_c, mask):
        """States of one chunk, masked and laid out (K, C, N) for the host-side Gram (CPU path)."""
        P = batched_probs(alpha, U_c)
        x, X = leak_scan(x, P, eps, mask)
        X = X * mask[:, None, None].astype(X.dtype)
        return x, jnp.transpose(X, (1, 0, 2))

    def closed_loop_map(x, W, alpha, eps):
        return (1.0 - eps) * x + eps * probs(alpha, x @ W)

    @functools.partial(jax.jit, static_argnames=("n_steps", "return_states"))
    def closed_loop(x0, W, alpha, eps, n_steps, return_states=False):
        y0 = x0 @ W

        def body(x, _):
            x = closed_loop_map(x, W, alpha, eps)
            y = x @ W
            return x, ((x, y) if return_states else y)
        x_final, out = jax.lax.scan(body, x0, None, length=n_steps)
        if return_states:
            X, Y = out
            return x_final, jnp.vstack((x0[None], X)), jnp.vstack((y0[None], Y))
        return x_final, None, jnp.vstack((y0[None], out))

    @functools.partial(jax.jit, static_argnames=("num_steps", "checkpoint_interval"))
    def lyapunov(x0, W, alpha, eps, Q0, num_steps, checkpoint_interval, dt, tiny):
        F = lambda x: closed_loop_map(x, W, alpha, eps)
        m = Q0.shape[1]
        n_checkpoints = max(num_steps // checkpoint_interval, 1)

        def body(carry, _):
            x, Q, lyap_sum, step, cps = carry
            x_next, f_jvp = jax.linearize(F, x)          # one primal + m tangent products
            JQ = jax.vmap(f_jvp, in_axes=1, out_axes=1)(Q)
            Q_new, R = jnp.linalg.qr(JQ)
            lyap_sum = lyap_sum + jnp.log(jnp.abs(jnp.diag(R)) + tiny)
            do_write = ((step + 1) % checkpoint_interval) == 0
            idx = jnp.minimum(step // checkpoint_interval, n_checkpoints - 1)
            cps = jnp.where(do_write, cps.at[idx].set((lyap_sum / (step + 1)) / dt), cps)
            return (x_next, Q_new, lyap_sum, step + 1, cps), None

        carry0 = (x0, Q0, jnp.zeros(m, x0.dtype), 0, jnp.zeros((n_checkpoints, m), x0.dtype))
        (x_final, _, lyap_sum, steps, cps), _ = jax.lax.scan(body, carry0, None, length=num_steps)
        le = (lyap_sum / steps) / dt
        return jnp.sort(le)[::-1], cps, x_final

    return dict(probs=jax.jit(probs), batched_probs=jax.jit(batched_probs), open_chunk=open_chunk,
                train_chunk=train_chunk, states_chunk=states_chunk, closed_loop=closed_loop, lyapunov=lyapunov,
                closed_loop_map=closed_loop_map)


@functools.lru_cache(maxsize=32)
def _lyapunov_Q0(n, m, seed, device):
    """Random orthonormal initial tangent basis (n, m); cached per (n, m, seed)."""
    with jax.default_device(device):
        Q0 = jnp.linalg.qr(jax.random.normal(jax.random.PRNGKey(seed), (n, m), dtype=jnp.float64))[0][:, :m]
    return jax.device_put(Q0, device)


def clear_kernel_cache():
    """Drop compiled kernels (call when moving to another qubit count in a long sweep)."""
    _kernels.cache_clear()
    _lyapunov_Q0.cache_clear()
    jax.clear_caches()


SOLVER_CHOLESKY, SOLVER_EIGH = 0, 1


def effective_dof(eigvals, betas):
    """Ridge effective degrees of freedom df(beta) = sum_i s_i / (s_i + beta) for eigenvalues s_i of G."""
    s = np.clip(np.asarray(eigvals, dtype=np.float64), 0.0, None)
    return np.array([float(np.sum(s / (s + b))) for b in np.atleast_1d(betas)])


def solve_normal_equations(G, B, beta, info=None):
    """Solve (G + beta I) W = B in float64, reading only the upper triangle of G (the host Gram
    is accumulated by dsyrk into the upper triangle). Cholesky first, like sklearn's 'cholesky'
    ridge; if G + beta I is numerically not positive definite, an eigen-decomposition
    pseudo-inverse (sklearn falls back to SVD in the same situation).

    info: optional dict; receives info["branch"] = SOLVER_CHOLESKY or SOLVER_EIGH (and, for the eigen
    branch, the number of eigen-directions kept). The eigen fallback truncates at N*eps*lambda_max, i.e. a
    much stronger regularisation than a tiny beta, so which branch ran matters."""
    B = np.asarray(B, dtype=np.float64)
    A = np.array(G, dtype=np.float64, order="F")          # the one N x N working copy
    A.flat[::A.shape[0] + 1] += float(beta)
    try:
        # an ill-conditioning *warning* keeps the Cholesky solution, as in sklearn
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", scipy.linalg.LinAlgWarning)
            Wsol = scipy.linalg.solve(A, B, assume_a="pos", lower=False, overwrite_a=True)
        if info is not None:
            info["branch"] = SOLVER_CHOLESKY
        return Wsol
    except (np.linalg.LinAlgError, scipy.linalg.LinAlgError):
        del A
        lam, V = np.linalg.eigh(np.asarray(G, dtype=np.float64), UPLO="U")
        lam = np.clip(lam, 0.0, None) + float(beta)
        keep = lam > lam.max() * len(lam) * np.finfo(float).eps    # pseudo-inverse on the null space
        inv = np.where(keep, 1.0 / np.where(keep, lam, 1.0), 0.0)
        if info is not None:
            info["branch"], info["n_kept"] = SOLVER_EIGH, int(keep.sum())
        return V @ ((V.T @ B) * inv[:, None])


def gram_statistics(G, S, n, upper_only):
    """Effective dimension of the reservoir features from the accumulated normal equations.

    G = X^T X (upper triangle only if ``upper_only``), S = X^T 1 (column sums), n rows. Returns the
    participation ratios PR = tr(C)^2 / ||C||_F^2 of the uncentred second moment C = G/n and of the
    centred covariance C = G/n - mu mu^T (1 <= PR <= N; PR = N for isotropic features), and tr(G)/N."""
    G = np.asarray(G)
    N = G.shape[0]
    d = np.diag(G).copy()
    if upper_only:
        fro2 = 2.0 * np.einsum("ij,ij->", G, G) - d @ d      # G is zero below the diagonal
        Gmu = _blas.dsymv(1.0, G, np.asarray(S, dtype=np.float64) / n, lower=0)
    else:
        fro2 = float(np.einsum("ij,ij->", G, G))
        Gmu = G @ (np.asarray(S, dtype=np.float64) / n)
    mu = np.asarray(S, dtype=np.float64) / n
    tr_u, fro2_u = d.sum() / n, fro2 / n**2
    tr_c = tr_u - mu @ mu
    fro2_c = fro2_u - 2.0 * (mu @ Gmu) / n + (mu @ mu) ** 2
    return {"pr_uncentred": float(tr_u**2 / fro2_u) if fro2_u > 0 else np.nan,
            "pr_centred": float(tr_c**2 / fro2_c) if fro2_c > 0 else np.nan,
            "mean_eig": float(d.sum() / N)}


@dataclass
class TrainingResult:
    """Readouts for every (training length, leak rate, beta) combination of one training pass.

    W has shape (n_lengths, n_leaks, n_betas, 2^q, dim). ``betas`` are the values passed in; with
    beta_mode='trace' they are relative factors and the ridge parameters actually used are
    ``beta_abs`` (same shape as W's first three axes). ``gram_stats[i][k]`` holds the
    gram_statistics of length i, leak k."""
    W: np.ndarray
    leak_rates: np.ndarray
    betas: np.ndarray
    n_rows: list
    x_washout: np.ndarray            # (n_leaks, 2^q) state after the first washout = first training state
    x_final: np.ndarray              # (n_leaks, 2^q) state after the last training input
    timings: dict = field(default_factory=dict)
    beta_abs: np.ndarray = None
    beta_mode: str = "absolute"
    gram_stats: list = None
    solver_branch: np.ndarray = None     # (n_lengths, n_leaks, n_betas): SOLVER_CHOLESKY / SOLVER_EIGH
    gram_eigvals: list = None            # [length][leak] eigenvalues of G (only with diagnostics=True)

    def get(self, leak_rate=None, beta=None, n_rows=None):
        def idx(values, v, name):
            values = list(np.asarray(values).tolist())
            if v is None:
                if len(values) != 1:
                    raise ValueError(f"several {name} values trained, pass one of {values}")
                return 0
            hits = [i for i, w in enumerate(values) if np.isclose(w, v, rtol=1e-12, atol=0)]
            if not hits:
                raise KeyError(f"{name}={v} not trained (have {values})")
            return hits[0]
        return self.W[idx(self.n_rows, n_rows, "n_rows"), idx(self.leak_rates, leak_rate, "leak_rate"),
                      idx(self.betas, beta, "beta")]


class QuantumReservoirNetwork:
    """QESN with fixed random parametrised circuit ``config`` on ``qubits`` qubits.

    ``rho_q``, ``sigma_in_q``, ``bias_in``, ``bias_out``, ``shots`` and ``snapshots`` are unused by the
    recurrence-free statevector reservoir; they are kept in the positional signature used by the pipeline.

    Options:
        layers      parametrised-block layers (default 5 for C11, 4 for C13/C14)
        device      where the *batched* work runs (training, washouts): 'cpu', 'gpu' or a
                    jax.Device. Default: the GPU if JAX sees one, else the CPU.
        seq_device  where the *sequential* work runs (closed loop, Lyapunov exponents). Default
                    'cpu': one small circuit per step is launch-bound on a GPU (~10x slower).
        backend     'fast' (QRC.fast_sim executor of the Qiskit circuit; the only backend)
        gram        'auto' (default), 'host' or 'device': where X^T X is accumulated (host_gram)
        chunk_size  time steps per batched circuit call (default: sized to DEFAULT_CHUNK_BYTES)
    """

    def __init__(self, rho_q, epsilon_q, sigma_in_q, tikh_q, bias_in, bias_out, qubits, N_units, dim,
                 config, shots=None, snapshots=1, layers=None, device=None, seq_device="cpu", chunk_size=None,
                 backend="fast", gram="auto"):
        from QRC import archs
        n_feat = archs.n_features(config, qubits, dim) if archs.is_arch(config) else 2**qubits
        if N_units != n_feat:
            raise ValueError(f"N_units must be {n_feat} (full probability readout of config {config})")
        self.rho_q, self.sigma_in_q, self.bias_in, self.bias_out = rho_q, sigma_in_q, bias_in, bias_out
        self.shots, self.snapshots = shots, snapshots
        self.epsilon_q = epsilon_q
        self.tikh_q = tikh_q
        self.qubits = int(qubits)
        self.N_units = int(N_units)
        self.dim = int(dim)
        self.config = int(config)
        self.layers = DEFAULT_LAYERS.get(self.config, 5) if layers is None else int(layers)
        self.device = _device(device)
        self.seq_device = _device(seq_device)
        self.chunk_size = chunk_size
        self.backend = backend
        if gram not in ("auto", "host", "device"):
            raise ValueError("gram must be 'auto', 'host' or 'device'")
        self.gram = gram
        self.alpha = None

    # ------------------------------------------------------------------ helpers
    @property
    def kernels(self):
        sub = sub_batch_size(self.qubits, self.device.platform)
        return _kernels(self.qubits, self.config, self.layers, self.backend, sub)

    def host_gram(self, n_leaks):
        """Where X^T X is accumulated (gram='auto'). CPU: on the host with BLAS dsyrk (half the
        flops, 2x faster than XLA's matmul). GPU: circuits always run on the GPU; the Gram stays
        on the device only for full-rate-fp64 GPUs (FP64_STRONG_GPUS) and if the K Gram matrices
        fit in GRAM_ON_DEVICE_MAX_BYTES. Otherwise each chunk of states is copied to the host for
        dsyrk, overlapped with the next chunk's circuits."""
        if self.device.platform == "cpu" or self.gram == "host":
            return True
        if self.gram == "device":
            return False
        kind = str(getattr(self.device, "device_kind", "")).upper()
        fp64_strong = any(tag in kind for tag in FP64_STRONG_GPUS)
        return (not fp64_strong) or n_leaks * self.N_units ** 2 * 8 > GRAM_ON_DEVICE_MAX_BYTES

    def _chunk(self, n_leaks=1, n_rows=None):
        """Rows per batched circuit call: sized to DEFAULT_CHUNK_BYTES, and for short sequences
        (washouts) to the next power of two >= n_rows so little work is spent on padding."""
        if self.chunk_size is not None:
            C = int(self.chunk_size)
        else:
            c = DEFAULT_CHUNK_BYTES // (8 * self.N_units * max(n_leaks, 1))
            C = int(min(4096, max(64, 2 ** int(np.log2(max(c, 1))))))
        if n_rows is not None and n_rows < C:
            C = int(max(16, 2 ** int(np.ceil(np.log2(max(n_rows, 1))))))
        return C

    def _put(self, a, dtype=jnp.float64, device=None):
        return jax.device_put(np.asarray(a, dtype=dtype), self.device if device is None else device)

    def _eps(self, leak_rates=None):
        eps = self.epsilon_q if leak_rates is None else leak_rates
        return np.atleast_1d(np.asarray(eps, dtype=np.float64))

    def alpha_size(self):
        return alpha_size(self.config, self.qubits, self.layers, self.dim)

    def generate_alpha(self, seed, alpha_range=4 * np.pi):
        """Fixed random circuit parameters, sized for this circuit: angles ~ U(0, alpha_range) for the
        Sim et al. ansatzes; for the metrology reservoirs (200-202) the weights of
        arXiv:2607.06500 (alpha_range unused)."""
        return _generate_alpha(self.config, self.qubits, self.layers, self.dim, seed, alpha_range)

    def _check_alpha(self, alpha, device=None):
        if isinstance(alpha, (list, tuple)):
            alpha = np.concatenate([np.ravel(a) for a in alpha])
        alpha = np.asarray(alpha, dtype=np.float64)
        if alpha.size < self.alpha_size():
            raise ValueError(f"config {self.config} with {self.qubits} qubits and {self.layers} layers "
                             f"needs {self.alpha_size()} angles, got {alpha.size}")
        return self._put(alpha, device=device)

    # ------------------------------------------------------------------ circuits
    def circuit_probs(self, alpha, u):
        """p(u): 2^q basis-state probabilities for one input."""
        d = self.seq_device
        return self.kernels["probs"](self._check_alpha(alpha, d), self._put(u, device=d))

    def circuit_probs_batch(self, alpha, U):
        """p(u_t) for a batch of inputs (T, dim) -> (T, 2^q)."""
        return self.kernels["batched_probs"](self._check_alpha(alpha), self._put(_as_2d(U)))

    # ------------------------------------------------------------------ open loop
    def _iter_chunks(self, n_rows, C, boundaries=()):
        """Yield (start, stop) row ranges of length <= C that never cross a boundary."""
        cuts = sorted({0, n_rows, *[b for b in boundaries if 0 < b < n_rows]})
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            for s in range(lo, hi, C):
                yield s, min(s + C, hi)

    def _pad(self, A, C):
        n = A.shape[0]
        if n == C:
            return A, np.ones(C, dtype=bool)
        pad = np.zeros((C - n,) + A.shape[1:], dtype=A.dtype)
        return np.concatenate([A, pad]), np.arange(C) < n

    def _open_loop(self, U, x0, alpha, leak_rates=None, return_states=False):
        """Run the reservoir over U for K leak rates. x0: (N,) or (K, N). Returns x_final (K, N)
        and, if requested, the states after each input (T, K, N) on the host."""
        U = _as_2d(U)
        eps = self._eps(leak_rates)
        K = eps.size
        alpha_d = self._check_alpha(alpha)
        x = np.broadcast_to(np.asarray(x0, dtype=np.float64), (K, self.N_units))
        x = self._put(x)
        eps_d = self._put(eps)
        C = self._chunk(K, U.shape[0])
        states = [] if return_states else None
        for s, e in self._iter_chunks(U.shape[0], C):
            U_c, mask = self._pad(np.asarray(U[s:e], dtype=np.float64), C)
            x, X = self.kernels["open_chunk"](x, alpha_d, eps_d, self._put(U_c), self._put(mask, bool))
            if return_states:
                states.append(np.asarray(X[: e - s]))
        X_all = np.concatenate(states) if return_states and states else None
        return x, X_all

    def quantum_openloop(self, U, x0, alpha, leak_rate=None):
        """Open loop for one leak rate (default self.epsilon_q). Returns (x_final, Xa) with
        Xa = [x0; states], shape (T+1, 2^q). Only for short sequences (washouts); training streams.
        Pass ``leak_rate`` explicitly when calling from several threads (no shared state)."""
        x_final, X = self._open_loop(U, x0, alpha, leak_rates=leak_rate, return_states=True)
        x0 = np.asarray(x0, dtype=np.float64).reshape(1, -1)
        X = X[:, 0, :] if X is not None else np.zeros((0, self.N_units))
        return np.asarray(x_final[0]), np.vstack((x0, X))

    def run_washout(self, alpha, U_washout, leak_rates=None):
        """Reservoir state(s) after a washout from x = 0. Returns (N,) or (K, N) if leak_rates given."""
        x_final, _ = self._open_loop(U_washout, np.zeros(self.N_units), alpha, leak_rates)
        x_final = np.asarray(x_final)
        return x_final if leak_rates is not None else x_final[0]

    # ------------------------------------------------------------------ training
    def train(self, U_washout, U_train, Y_train, alpha, leak_rates=None, betas=None, n_rows=None,
              verbose=True, beta_mode="absolute"):
        """Streamed training for several leak rates, betas and nested training lengths at once.

        Args:
            U_washout: (T_w, dim) or (1, T_w, dim) washout inputs, starting from x = 0.
            U_train, Y_train: (T, dim) training inputs / targets, Y_train[t] = u_{t+1}.
            leak_rates: iterable of eps (default: self.epsilon_q).
            betas: iterable of Tikhonov factors (default: self.tikh_q).
            n_rows: iterable of training lengths in rows, all <= T (default: [T]). All windows start
                at the first training row, so one pass serves all of them.
            beta_mode: 'absolute' (default) or 'trace' (see train_segments).
        Returns: TrainingResult (W of shape (n_lengths, n_leaks, n_betas, 2^q, dim)).
        """
        return self.train_segments([(U_washout, U_train, Y_train)], alpha, leak_rates=leak_rates, betas=betas,
                                   n_rows=n_rows, verbose=verbose, beta_mode=beta_mode)

    def train_segments(self, segments, alpha, leak_rates=None, betas=None, n_rows=None, verbose=True,
                       beta_mode="absolute", diagnostics=False):
        """Streamed training on several independent trajectories (segments) pooled in one ridge problem.

        Args:
            segments: list of (U_washout, U_train, Y_train). Each segment restarts the reservoir from
                x = 0, is washed out on its own U_washout, then its training rows are added to the
                shared normal equations (washout rows are never fitted).
            n_rows: cumulative training row counts (over the concatenated segments, in order) at which
                a readout is solved; default: all rows. One pass serves all of them.
            beta_mode: 'absolute': ridge parameter = beta. 'trace': ridge parameter =
                beta * tr(G_k) / N (G_k = X^T X of leak rate k at that length), i.e. relative to the
                mean eigenvalue of G, so one grid of betas means the same across qubit counts, leak
                rates and training lengths.
        Returns: TrainingResult (W of shape (n_lengths, n_leaks, n_betas, 2^q, dim)).
        """
        segs = []
        for U_w, U_t, Y_t in segments:
            U_t, Y_t = _as_2d(U_t), _as_2d(Y_t)
            if U_t.shape[0] != Y_t.shape[0]:
                raise ValueError(f"U_train has {U_t.shape[0]} rows, Y_train {Y_t.shape[0]}")
            segs.append((U_w, U_t, Y_t))
        if not segs:
            raise ValueError("no training segments")
        if beta_mode not in ("absolute", "trace"):
            raise ValueError("beta_mode must be 'absolute' or 'trace'")
        T = sum(U_t.shape[0] for _, U_t, _ in segs)
        eps = self._eps(leak_rates)
        K = eps.size
        betas = np.atleast_1d(np.asarray(self.tikh_q if betas is None else betas, dtype=np.float64))
        n_rows = sorted({int(r) for r in ([T] if n_rows is None else n_rows)})
        if n_rows[0] <= 0 or n_rows[-1] > T:
            raise ValueError(f"n_rows must be in [1, {T}], got {n_rows}")
        alpha_d = self._check_alpha(alpha)
        eps_d = self._put(eps)
        timings = {"washout": 0.0}

        N, d = self.N_units, segs[0][2].shape[1]
        C = self._chunk(K)
        W = np.zeros((len(n_rows), K, betas.size, N, d))
        beta_abs = np.zeros((len(n_rows), K, betas.size))
        solver_branch = np.zeros((len(n_rows), K, betas.size), dtype=np.int8)
        gram_eigvals = [[None] * K for _ in range(len(n_rows))] if diagnostics else None
        gram_stats = [None] * len(n_rows)
        t_solve = 0.0
        host = self.host_gram(K)
        if host:
            # upper triangle of X^T X accumulated in place by dsyrk (Fortran-ordered, per leak rate)
            G = [np.zeros((N, N), order="F") for _ in range(K)]
            B = np.zeros((K, N, d))
            S = np.zeros((K, N))
        else:
            G = self._put(np.zeros((K, N, N)))
            B = self._put(np.zeros((K, N, d)))
            S = self._put(np.zeros((K, N)))

        def solve_snapshot(e):
            nonlocal t_solve
            ts = time.perf_counter()
            i = n_rows.index(e)
            B_h = B if host else np.asarray(B)
            S_h = S if host else np.asarray(S)
            stats = []
            for k in range(K):
                G_k = G[k] if host else np.asarray(G[k])
                stats.append(gram_statistics(G_k, S_h[k], e, upper_only=host))
                scale = np.trace(G_k) / N if beta_mode == "trace" else 1.0
                for b, beta in enumerate(betas):
                    beta_abs[i, k, b] = beta * scale
                    info = {}
                    W[i, k, b] = solve_normal_equations(G_k, B_h[k], beta_abs[i, k, b], info=info)
                    solver_branch[i, k, b] = info.get("branch", SOLVER_CHOLESKY)
                if diagnostics:
                    gram_eigvals[i][k] = np.linalg.eigvalsh(np.asarray(G_k, dtype=np.float64), UPLO="U")
                del G_k
            gram_stats[i] = stats
            t_solve += time.perf_counter() - ts

        def accumulate(Xk_dev, Y_c, e):
            Xk = np.asarray(Xk_dev)                  # (K, C, N); zero-copy on CPU, D2H copy on GPU
            for k in range(K):
                # Xk[k].T is Fortran-contiguous (N, C): G += Xk[k]^T Xk[k] without copies
                G[k] = _blas.dsyrk(1.0, Xk[k].T, beta=1.0, c=G[k], trans=0, lower=0, overwrite_c=1)
                B[k] += Xk[k].T @ Y_c
                S[k] += Xk[k].sum(axis=0)
            if e in n_rows:
                solve_snapshot(e)

        t_all = time.perf_counter()
        pending = None
        x_washout = None
        offset = 0                                   # training rows of the previous segments
        for U_w, U_t, Y_t in segs:
            if offset >= n_rows[-1]:
                break
            t0 = time.perf_counter()
            x, _ = self._open_loop(U_w, np.zeros(self.N_units), alpha, eps)
            if x_washout is None:
                x.block_until_ready()
                x_washout = np.asarray(x)
            timings["washout"] += time.perf_counter() - t0
            T_s = U_t.shape[0]
            cuts = [r - offset for r in n_rows if offset < r < offset + T_s]
            for s, e in self._iter_chunks(T_s, C, cuts):
                if offset + s >= n_rows[-1]:
                    break
                U_c, mask = self._pad(np.asarray(U_t[s:e], dtype=np.float64), C)
                Y_c, _ = self._pad(np.asarray(Y_t[s:e], dtype=np.float64), C)
                if host:
                    # dispatch this chunk's circuits (async), then do the previous chunk's Gram meanwhile
                    x, Xk = self.kernels["states_chunk"](x, alpha_d, eps_d, self._put(U_c), self._put(mask, bool))
                    if pending is not None:
                        accumulate(*pending)
                    pending = (Xk, Y_c, offset + e)
                else:
                    x, G, B, S = self.kernels["train_chunk"](x, G, B, S, alpha_d, eps_d, self._put(U_c),
                                                             self._put(Y_c), self._put(mask, bool))
                    if offset + e in n_rows:
                        G.block_until_ready()
                        solve_snapshot(offset + e)
            offset += T_s
        if pending is not None:
            accumulate(*pending)
        timings["states_and_gram"] = time.perf_counter() - t_all - t_solve - timings["washout"]
        timings["solve"] = t_solve
        x_final = np.asarray(x)
        del G, B, S
        if verbose:
            print(f"QESN train: q={self.qubits} c={self.config} T={T} segments={len(segs)} leaks={K} "
                  f"betas={betas.size} lengths={len(n_rows)} | washout {timings['washout']:.1f}s, "
                  f"states+Gram {timings['states_and_gram']:.1f}s, solve {timings['solve']:.1f}s")
        return TrainingResult(W=W, leak_rates=eps, betas=betas, n_rows=n_rows, x_washout=x_washout,
                              x_final=x_final, timings=timings, beta_abs=beta_abs, beta_mode=beta_mode,
                              gram_stats=gram_stats, solver_branch=solver_branch, gram_eigvals=gram_eigvals)

    # ------------------------------------------------------------------ closed loop
    def quantum_closedloop(self, N, x0, Wout_q, alpha, return_states=False, leak_rate=None):
        """Closed-loop forecast of N steps from state x0. Returns (X or None, Y), Y of shape
        (N+1, dim) including y0 = x0 @ W. States are only built if return_states=True.
        Thread-safe when ``leak_rate`` is passed."""
        d = self.seq_device
        _, X, Y = self.kernels["closed_loop"](
            self._put(x0, device=d), self._put(Wout_q, device=d), self._check_alpha(alpha, d),
            self._put(float(self._eps(leak_rate)[0]), device=d), n_steps=int(N), return_states=return_states)
        return (np.asarray(X) if X is not None else None), np.asarray(Y)

    # ------------------------------------------------------------------ Lyapunov exponents
    def compute_lyapunov_exponents_xin2_jvp(self, prob_init, W_out, alpha, num_steps=1000, num_exponents=8,
                                            U_washout=None, checkpoint_interval: int = 50,
                                            prng_seed: int = 0, eps: float = 1e-12, dt_KS: float = 0.25,
                                            leak_rate=None):
        """QR/Benettin Lyapunov spectrum of the closed-loop map x -> (1-e)x + e p(W^T x).

        Returns the sorted LEs per unit time, the running estimates at checkpoints and the final state;
        each step does one ``jax.linearize``. ``eps`` is the log floor; the reservoir leak rate is ``leak_rate`` (default self.epsilon_q)."""
        n = int(np.asarray(prob_init).shape[0])
        m = min(num_exponents, n)
        x0 = np.asarray(prob_init, dtype=np.float64)
        if U_washout is not None:
            x0, _ = self.quantum_openloop(U_washout, x0, alpha, leak_rate=leak_rate)
        Q0 = _lyapunov_Q0(n, m, int(prng_seed), self.seq_device)
        d = self.seq_device
        le, cps, x_final = self.kernels["lyapunov"](
            self._put(x0, device=d), self._put(W_out, device=d), self._check_alpha(alpha, d),
            self._put(float(self._eps(leak_rate)[0]), device=d), Q0, num_steps=int(num_steps),
            checkpoint_interval=int(checkpoint_interval), dt=float(dt_KS), tiny=float(eps))
        return np.asarray(le), np.asarray(cps), np.asarray(x_final)

    compute_lyapunov_exponents = compute_lyapunov_exponents_xin2_jvp
