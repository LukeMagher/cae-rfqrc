"""Lyapunov spectra as *distributions*: finite-time blocks, reference bands and comparison tests.

A Lyapunov exponent estimated over a finite time H is a random variable: after the running mean
has plateaued it still fluctuates, by an amount that shrinks roughly like 1/sqrt(H). Comparing a
QESN estimate with a reference value therefore needs the spread of the estimator at that horizon:

* ``ks_lyapunov_history`` / CAE.neuralnetwork.latent_lyapunov(return_history=True) give the
  log |R_ii| of every reorthonormalisation step of a long reference run. Summing them over
  non-overlapping windows of length H gives the *finite-time distribution* of the reference
  exponents at horizon H (``finite_time_distribution``).
* The QESN run gives running means at checkpoints; ``blocks_from_checkpoints`` turns them back
  into per-block exponents, the burn-in blocks are dropped, and the estimate is the mean of the
  remaining blocks (horizon H = n_blocks * block time).
* ``compare_spectra`` reports, per exponent: the QESN value, the reference mean, the percentile of
  the QESN value in the reference finite-time distribution at the same horizon (``in_band`` if
  inside the central 95%), a z-score with batch-means standard errors of both estimates, and
  errors. The Kaplan-Yorke dimension gets the same percentile treatment.
"""
import numpy as np
from scipy.fft import fft, ifft
from scipy.stats import norm


def ks_lyapunov_history(ks, m=12, tau=2000.0, T=20.0, n_steps=2000, epsilon=1e-5, seed=1):
    """KS.compute_lyapunov_exponents with the per-step log|R_ii| kept (same arithmetic, so the
    exponents are bit-identical; tests/test_quick.py). Starts from ks.u, which is not modified.
    Returns logs (n_steps, m); exponents = logs.sum(0) / (n_steps T)."""
    u = ks.u.copy()
    u_hat = ks.u_hat.copy() if ks.u_hat is not None else fft(u)
    for _ in range(int(tau / ks.dt)):                 # transient, as KS.step()
        u_hat = ks.etdrk4(u_hat)
        u = np.real(ifft(u_hat))
    u_ref, u_hat_ref = u, u_hat
    rng = np.random.default_rng(seed)
    Q = np.zeros((ks.N, m))
    for i in range(m):
        Q[:, i] = rng.standard_normal(ks.N)
    Q, _ = np.linalg.qr(Q)
    n_sub = int(T / ks.dt)
    logs = np.zeros((n_steps, m))
    for j in range(n_steps):
        V = np.empty((m + 1, ks.N), dtype=complex)
        V[0] = u_hat_ref
        V[1:] = fft(u_ref[None, :] + epsilon * Q.T, axis=-1)
        for _ in range(n_sub):
            V = ks.etdrk4(V)
        Wb = np.real(ifft(V, axis=-1))
        u_j = Wb[0].copy()
        Psi_Q = ((Wb[1:] - u_j[None, :]) / epsilon).T
        Q_new, R = np.linalg.qr(Psi_Q)
        for i in range(m):
            if R[i, i] < 0:
                R[i, i] = -R[i, i]
                Q_new[:, i] = -Q_new[:, i]
        logs[j] = np.log(np.diag(R))
        Q, u_ref, u_hat_ref = Q_new, u_j, V[0].copy()
    return logs


def kaplan_yorke(les):
    """Kaplan-Yorke dimension of a spectrum (sorted descending inside). If all partial sums stay
    positive, the dimension is at least len(les): returns len(les) (a lower bound)."""
    le = np.sort(np.asarray(les, dtype=np.float64))[::-1]
    c = np.cumsum(le)
    if c[0] < 0:
        return 0.0
    neg = np.nonzero(c < 0)[0]
    if neg.size == 0:
        return float(len(le))
    j = neg[0]                                       # first k with sum_{i<=k} < 0 (0-based)
    return float(j + c[j - 1] / abs(le[j]))


def blocks_from_checkpoints(cps):
    """Per-block exponents from running means at equally spaced checkpoints: cps[k] is the mean of
    blocks 0..k, so block k = (k+1) cps[k] - k cps[k-1]."""
    cps = np.asarray(cps, dtype=np.float64)
    k = np.arange(1, cps.shape[0] + 1)[:, None]
    tot = cps * k
    return np.diff(np.vstack([np.zeros((1, cps.shape[1])), tot]), axis=0)


def finite_time_distribution(logs, T_block, window_blocks):
    """Exponents estimated over non-overlapping windows of ``window_blocks`` reference steps:
    (n_windows, m), per unit time."""
    logs = np.asarray(logs, dtype=np.float64)
    n = (logs.shape[0] // window_blocks) * window_blocks
    if n == 0:
        raise ValueError(f"reference run ({logs.shape[0]} blocks) shorter than one window ({window_blocks})")
    return logs[:n].reshape(-1, window_blocks, logs.shape[1]).sum(1) / (window_blocks * T_block)


def batch_means_se(blocks, n_batches=10):
    """Standard error of the mean of a correlated block series by batch means (per column)."""
    blocks = np.asarray(blocks, dtype=np.float64)
    nb = min(n_batches, blocks.shape[0])
    if nb < 2:
        return np.full(blocks.shape[1], np.nan)
    n = (blocks.shape[0] // nb) * nb
    means = blocks[:n].reshape(nb, -1, blocks.shape[1]).mean(1)
    return means.std(0, ddof=1) / np.sqrt(nb)


def reference_summary(logs, T_block):
    """Mean spectrum, its batch-means standard error and KY dimension of a reference history."""
    blocks = np.asarray(logs) / T_block
    le = blocks.mean(0)
    return {"les": le, "se": batch_means_se(blocks, 20), "ky": kaplan_yorke(le), "n_blocks": blocks.shape[0],
            "time": blocks.shape[0] * T_block}


def compare_spectra(q_blocks, q_block_time, ref_logs, ref_T, m_cmp=None, n_batches=10, band=0.95):
    """Compare a QESN finite-time spectrum with a reference history (see module docstring).

    q_blocks: (n_blocks, m_q) per-block QESN exponents after burn-in; q_block_time: time per block.
    ref_logs: (n_ref, m_ref) per-step log|R_ii| of the reference; ref_T: time per reference step.
    Returns a flat dict (lists for per-exponent values) plus the reference band."""
    q_blocks = np.asarray(q_blocks, dtype=np.float64)
    ref_logs = np.asarray(ref_logs, dtype=np.float64)
    m = min(q_blocks.shape[1], ref_logs.shape[1]) if m_cmp is None else int(m_cmp)
    H = q_blocks.shape[0] * q_block_time
    q_le = q_blocks.mean(0)
    q_se = batch_means_se(q_blocks, n_batches)
    ref = reference_summary(ref_logs, ref_T)
    window = max(1, int(round(H / ref_T)))
    ft = finite_time_distribution(ref_logs, ref_T, window)          # (n_windows, m_ref)
    lo_q, hi_q = (1 - band) / 2, 1 - (1 - band) / 2

    # QESN exponents sorted descending (QR order may swap near-degenerate exponents); per-window
    # reference spectra are sorted the same way so percentiles compare like with like.
    order = np.argsort(q_le)[::-1]
    q_sorted, q_se_sorted = q_le[order], q_se[order]
    ft_sorted = -np.sort(-ft, axis=1)
    pct = np.array([np.mean(ft_sorted[:, i] <= q_sorted[i]) for i in range(m)])
    lo, hi = np.quantile(ft_sorted[:, :m], lo_q, axis=0), np.quantile(ft_sorted[:, :m], hi_q, axis=0)
    in_band = (q_sorted[:m] >= lo) & (q_sorted[:m] <= hi)
    ref_le = ref["les"][:m]
    z = (q_sorted[:m] - ref_le) / np.sqrt(q_se_sorted[:m] ** 2 + ref["se"][:m] ** 2)
    p_z = 2 * norm.sf(np.abs(z))

    ky_q = kaplan_yorke(q_le)
    ky_ft = np.array([kaplan_yorke(r) for r in ft])
    return {
        "le_qesn": q_sorted.tolist(), "le_qesn_se": q_se_sorted.tolist(), "le_ref": ref["les"].tolist(),
        "le_ref_se": ref["se"].tolist(), "le_band_lo": lo.tolist(), "le_band_hi": hi.tolist(),
        "le_pct": pct.tolist(), "le_in_band": in_band.astype(int).tolist(), "le_z": z.tolist(), "le_p": p_z.tolist(),
        "le_horizon": float(H), "le_ref_windows": int(ft.shape[0]),
        # headline numbers
        "le1_qesn": float(q_sorted[0]), "le1_ref": float(ref_le[0]),
        "le1_rel_err": float(abs(q_sorted[0] - ref_le[0]) / abs(ref_le[0])),
        "le1_in_band": int(in_band[0]), "le1_pct": float(pct[0]), "le1_z": float(z[0]),
        "le_in_band_frac": float(np.mean(in_band)),
        "le_spec_err": float(np.linalg.norm(q_sorted[:m] - ref_le) / abs(ref_le[0])),   # in units of LE1
        "ky_qesn": ky_q, "ky_ref": ref["ky"], "ky_pct": float(np.mean(ky_ft <= ky_q)),
        "ky_in_band": int(np.quantile(ky_ft, lo_q) <= ky_q <= np.quantile(ky_ft, hi_q)),
        "le1_chaotic": int(q_sorted[0] > 0),
    }
