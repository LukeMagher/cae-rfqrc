"""Galilean frame of the Kuramoto-Sivashinsky equation.

KS, u_t + u u_x + u_xx + u_xxxx = 0 on a periodic domain, conserves the spatial mean
c = <u>_x and is Galilean invariant: if v solves KS, so does u(x, t) = c + v(x - c t, t). A
trajectory with mean c is therefore the zero-mean dynamics carried along at speed c. Two
trajectories with different means are the *same* dynamics seen from frames moving at different
speeds, but in a fixed frame their patterns drift at different speeds. A latent forecaster
(CAE + reservoir) cannot tell them apart, because the mean is nearly invisible in a single encoded
snapshot.

The map that removes this ambiguity is exact:

    u_ref(x, t) = u(x + (c - c_ref) t, t) - c + c_ref

turns any solution with mean c into a solution with mean c_ref (substitute u = c + v(x - c t, t)).
The spatial shift is applied in Fourier space (u_k -> u_k exp(i k s)), which is exact for the
band-limited spectral solution, so the transform introduces no interpolation error. The mean c is
measured from any single snapshot (it is conserved). The inverse map takes forecasts made in the
reference frame back to the lab frame:

    u(x, t) = u_ref(x - (c - c_ref) t, t) + c - c_ref.

Both maps are isometries of the deviation u - <u> for fields without energy at the Nyquist mode
(true for resolved KS: on the attractor the modes above ~N/8 are at round-off for N=512, L=22; a
non-grid shift of the real Nyquist mode is not norm-preserving): a shift preserves the L2 norm, and truth and
forecast are shifted by the same amount at the same t. Forecast errors (NRMSE, VPT) are therefore
identical in the two frames; only statistics of u itself (e.g. its pointwise PDF) move by the
constant c - c_ref.

`t` is the time since an arbitrary origin t0, which only changes the constant phase of the frame.
Any t0 gives a valid KS solution in the reference frame; t0 = start of the forecast window is
the natural choice for deployment.
"""
import numpy as np
from scipy.fft import fft, ifft, fftfreq


def wavenumbers(N, L):
    return 2 * np.pi * fftfreq(N, d=L / N)


def spatial_mean(u):
    """Conserved spatial mean of one or many snapshots (last axis = x)."""
    return np.mean(np.asarray(u, dtype=np.float64), axis=-1)


def shift(u, s, L):
    """Periodic spatial shift u(x) -> u(x + s) (s scalar or one per row), exact in Fourier space."""
    u = np.asarray(u, dtype=np.float64)
    k = wavenumbers(u.shape[-1], L)
    s = np.asarray(s, dtype=np.float64)
    phase = np.exp(1j * k * s[..., None]) if s.ndim else np.exp(1j * k * s)
    return np.real(ifft(fft(u, axis=-1) * phase, axis=-1))


def to_reference(U, c, c_ref, t, L):
    """Lab frame -> reference frame. U: (T, N) snapshots at times t (T,), mean c."""
    t = np.asarray(t, dtype=np.float64)
    return shift(U, (c - c_ref) * t, L) - c + c_ref


def from_reference(U_ref, c, c_ref, t, L):
    """Reference frame -> lab frame (inverse of to_reference)."""
    t = np.asarray(t, dtype=np.float64)
    return shift(U_ref, -(c - c_ref) * t, L) + c - c_ref


def fourier_phase(k, c, c_ref, t):
    """Phase factor exp(i k (c - c_ref) t) applied to Fourier coefficients (used during integration)."""
    return np.exp(1j * k * (c - c_ref) * t)
