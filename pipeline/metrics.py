"""Forecast and long-term-statistics metrics (pure numpy, no model code).

VPT: first lead time at which the normalised RMSE exceeds the threshold, in Lyapunov times,
exactly as in QRC.evaluation._summarise / lorenz63_timeseries_plot_qml4:
    err_t = sqrt(mean_j (y_tj - yhat_tj)^2) / sigma,   VPT = argmax(err > thr) / N_lyap.
If the threshold is never crossed within the forecast, VPT = forecast length (right-censored;
the flag is returned so analyses can treat it).

Long-term statistics compare samples through their quantile functions: the Wasserstein-1
distance between two 1-D distributions is the L1 distance of their quantile functions,
W1 = int_0^1 |F_a^-1(p) - F_b^-1(p)| dp, approximated on n equispaced levels. The same
estimator is used for predictions, references and noise floors, so they are comparable.
"""
import numpy as np


def nrmse(Y, Yh, sigma):
    """Per-time-step normalised RMSE over the state components: (T,)."""
    Y, Yh = np.asarray(Y, dtype=np.float64), np.asarray(Yh, dtype=np.float64)
    return np.sqrt(np.mean((Y - Yh) ** 2, axis=1)) / sigma


def vpt_from_error(err, threshold, n_lyap):
    """(VPT in LT, censored). err[0] is the first prediction (lead time 0)."""
    above = np.asarray(err) > threshold
    if above.any():
        return float(np.argmax(above)) / n_lyap, False
    return len(err) / n_lyap, True


def quantile_levels(n):
    return (np.arange(n) + 0.5) / n


def quantiles(x, n, axis=0):
    """Quantile function of x on n levels along axis (columns treated independently)."""
    return np.quantile(np.asarray(x, dtype=np.float64), quantile_levels(n), axis=axis)


def w1_quantiles(qa, qb):
    """Wasserstein-1 from two quantile functions on the same levels (per column if 2-D)."""
    return np.mean(np.abs(np.asarray(qa) - np.asarray(qb)), axis=0)


# --------------------------------------------------------------------------- latent statistics
def latent_stats(Z, n_q):
    """Summary of a latent sample Z (T, d) used by latent_compare."""
    Z = np.asarray(Z, dtype=np.float64)
    return {"q": quantiles(Z, n_q), "mean": Z.mean(0), "std": Z.std(0)}


def latent_compare(pred, ref):
    """Distances between two latent_stats. W1 per dimension is normalised by the reference std,
    so values are comparable across latent dimensions (0 = identical marginals)."""
    w1 = w1_quantiles(pred["q"], ref["q"]) / ref["std"]
    return {"lt_w1_latent": float(np.mean(w1)), "lt_w1_latent_max": float(np.max(w1)),
            "lt_w1_latent_dims": w1,
            "lt_mean_err": float(np.mean(np.abs(pred["mean"] - ref["mean"]) / ref["std"])),
            "lt_std_ratio": float(np.mean(pred["std"] / ref["std"])),
            "lt_std_ratio_min": float(np.min(pred["std"] / ref["std"]))}


# --------------------------------------------------------------------------- physical statistics
def physical_stats(U, n_q, n_modes, frame_stride=1):
    """Statistics of a physical KS sample U (T, N): pointwise PDF of u, PDF of the energy
    E(t) = mean_x u^2, time-averaged energy spectrum of the first n_modes Fourier modes."""
    U = np.asarray(U[::frame_stride], dtype=np.float64)
    E = np.mean(U ** 2, axis=1)
    spec = np.mean(np.abs(np.fft.rfft(U, axis=1)[:, 1:n_modes + 1]) ** 2, axis=0) / U.shape[1] ** 2
    return {"u_q": quantiles(U.ravel(), n_q), "E_q": quantiles(E, n_q), "E_mean": float(E.mean()),
            "E_std": float(E.std()), "u_std": float(U.std()), "spectrum": spec, "n_frames": U.shape[0]}


def physical_compare(pred, ref):
    """W1 of the u-PDF (/ std u) and of the energy PDF (/ std E), relative mean-energy error and the
    RMS log10 error of the energy spectrum, between two physical_stats."""
    return {"lt_w1_u": float(w1_quantiles(pred["u_q"], ref["u_q"]) / ref["u_std"]),
            "lt_w1_energy": float(w1_quantiles(pred["E_q"], ref["E_q"]) / ref["E_std"]),
            "lt_energy_err": float(abs(pred["E_mean"] - ref["E_mean"]) / ref["E_mean"]),
            "lt_spectrum_err": float(np.sqrt(np.mean((np.log10(pred["spectrum"]) - np.log10(ref["spectrum"])) ** 2)))}


def bootstrap_ci(x, n_boot=2000, level=0.95, seed=0, stat=np.mean):
    """Percentile bootstrap CI of stat(x) (1-D)."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    b = np.array([stat(x[rng.integers(0, x.size, x.size)]) for _ in range(n_boot)])
    a = (1 - level) / 2
    return float(np.quantile(b, a)), float(np.quantile(b, 1 - a))


# --------------------------------------------------------------------------- physical statistics, v2 (tier 0)
# The v1 statistics above are kept unchanged for reproducibility. v2 differs in three ways:
#  * callers pass mean-corrected decoded fields (LatentData.decode_physical): KS conserves the spatial
#    mean exactly, the decoders do not (offset up to 0.09), and the offset dominated the v1 u-PDF error;
#  * the spectrum error uses the energetic modes k = 1..n_modes (default 8, > 99.99% of the energy);
#    modes k >= 10 sit at the decoder's float32 noise floor (~1e-6 vs < 1e-8 true) and made v1 a CAE metric;
#  * derivative statistics: PDFs of u_x, u_xx and their joint PDF (Hellinger distance on a fixed grid).
DERIV_KMAX = 10     # derivative statistics use modes |k| <= 10: decoder float32 noise at higher k, amplified by
                    # k^2 / k^4, otherwise dominates u_xx (CAE floor 9.5 std); the true field has < 0.1% of its
                    # u_xx variance above k = 10 at L = 22


def _spectral_derivatives(U, Lx, kmax=DERIV_KMAX):
    N = U.shape[-1]
    k = 2 * np.pi * np.fft.rfftfreq(N, d=Lx / N)
    F = np.fft.rfft(U, axis=-1)
    if kmax is not None:
        F[..., kmax + 1:] = 0
    return np.fft.irfft(1j * k * F, n=N, axis=-1), np.fft.irfft(-(k ** 2) * F, n=N, axis=-1)


def joint_edges(Ux, Uxx, n_bins=40, lo=0.002, hi=0.998):
    """Fixed bin edges for the (u_x, u_xx) joint PDF from a reference sample."""
    ex = np.linspace(*np.quantile(Ux, [lo, hi]), n_bins + 1)
    exx = np.linspace(*np.quantile(Uxx, [lo, hi]), n_bins + 1)
    return ex, exx


def physical_stats2(U, n_q, Lx, n_modes=8, edges=None, frame_stride=1):
    """Statistics of a (mean-corrected) physical sample U (T, N): quantiles of u, E = <u^2>_x, u_x, u_xx;
    time-averaged spectrum of modes 1..n_modes; joint (u_x, u_xx) histogram on `edges` (if given)."""
    U = np.asarray(U[::frame_stride], dtype=np.float64)
    E = np.mean(U ** 2, axis=1)
    Ux, Uxx = _spectral_derivatives(U, Lx)
    spec = np.mean(np.abs(np.fft.rfft(U, axis=1)[:, 1:n_modes + 1]) ** 2, axis=0) / U.shape[1] ** 2
    out = {"u_q": quantiles(U.ravel(), n_q), "E_q": quantiles(E, n_q), "ux_q": quantiles(Ux.ravel(), n_q),
           "uxx_q": quantiles(Uxx.ravel(), n_q), "E_mean": float(E.mean()), "E_std": float(E.std()),
           "u_std": float(U.std()), "ux_std": float(Ux.std()), "uxx_std": float(Uxx.std()), "spectrum": spec,
           "n_frames": U.shape[0]}
    if edges is not None:
        h, _, _ = np.histogram2d(Ux.ravel(), Uxx.ravel(), bins=edges)
        out["joint"] = h / max(h.sum(), 1.0)
    return out


def physical_compare2(pred, ref):
    """Distances between two physical_stats2 (W1 normalised by the reference std)."""
    out = {"lt2_w1_u": float(w1_quantiles(pred["u_q"], ref["u_q"]) / ref["u_std"]),
           "lt2_w1_energy": float(w1_quantiles(pred["E_q"], ref["E_q"]) / ref["E_std"]),
           "lt2_energy_err": float(abs(pred["E_mean"] - ref["E_mean"]) / ref["E_mean"]),
           "lt2_w1_ux": float(w1_quantiles(pred["ux_q"], ref["ux_q"]) / ref["ux_std"]),
           "lt2_w1_uxx": float(w1_quantiles(pred["uxx_q"], ref["uxx_q"]) / ref["uxx_std"]),
           "lt2_spectrum_err": float(np.sqrt(np.mean((np.log10(np.maximum(pred["spectrum"], 1e-300))
                                                      - np.log10(ref["spectrum"])) ** 2)))}
    if "joint" in pred and "joint" in ref:
        out["lt2_hellinger_joint"] = float(np.sqrt(0.5 * np.sum((np.sqrt(pred["joint"]) - np.sqrt(ref["joint"])) ** 2)))
    return out


def run_stability(Z, ref_latent, lo=-0.5, hi=1.5):
    """Per-run diagnostics of a latent closed loop Z (T, d) in scaled units (training data in [0, 1])."""
    Z = np.asarray(Z, dtype=np.float64)
    finite = bool(np.all(np.isfinite(Z)))
    if not finite:
        return {"finite": 0, "w1": np.inf, "std_ratio_min": np.nan, "std_ratio_max": np.nan, "frac_outside": 1.0}
    c = latent_compare(latent_stats(Z, ref_latent["q"].shape[0]), ref_latent)
    ratio = Z.std(0) / ref_latent["std"]
    return {"finite": 1, "w1": c["lt_w1_latent"], "std_ratio_min": float(ratio.min()),
            "std_ratio_max": float(ratio.max()), "frac_outside": float(np.mean((Z < lo) | (Z > hi)))}


STABILITY_DEFAULTS = {"w1_max": 1.0, "std_min": 0.5, "std_max": 2.0, "outside_max": 0.01}


def run_is_stable(r, th=None):
    """One closed loop stays on the attractor: finite, latent W1 (in reference std) <= w1_max, every latent
    std ratio within [std_min, std_max] (no collapse / explosion), fraction outside the training box <= outside_max.
    Shared by the validation stability screen and the G_stable gate."""
    th = {**STABILITY_DEFAULTS, **(th or {})}
    return bool(r["finite"]) and r["w1"] <= th["w1_max"] and th["std_min"] <= r["std_ratio_min"] \
        and r["std_ratio_max"] <= th["std_max"] and r["frac_outside"] <= th["outside_max"]
