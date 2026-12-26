"""True and decoded field on the first test window (Fig. 4).

    python analysis/field_window.py [--L 10] [--n-lt 10]        -> data/analysis/field_window.npz

The file holds the true field of the first test window after the washout, the field decoded from its latent states
by the autoencoder with L latent dimensions, and the constants that analysis/make_figures.py needs to draw Fig. 4:
    u            true field, (time steps, grid points), as stored in the cache (phys_test.npy)
    u_decoded    decoder output for the encoded true states, before the spatial mean is imposed
    frame_mean   spatial mean of the data, which the decoded field with the mean imposed takes, Eq. (9) of the paper
    sigma_u      normalization of the NRMSE (root-mean-square of the training fields)
    n_lyap       time steps per Lyapunov time
    domain       length of the domain
    L, n_lt, traj, start   latent dimension, length in Lyapunov times, trajectory and first time step of the window
"""
import argparse

import numpy as np

from common import out_path, store


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=10)
    ap.add_argument("--n-lt", type=float, default=10)
    a = ap.parse_args()
    st = store("paper")
    lat = st.latent(a.L)
    w = st.windows("test")[0]
    s, n = w["start"] + st.n_wash, int(a.n_lt * st.n_lyap)
    u = np.asarray(st.phys("test")[w["traj"], s:s + n])
    u_decoded = np.asarray(lat.decode(lat.scaled("test")[w["traj"], s:s + n]))
    np.savez_compressed(out_path("field_window.npz"), u=u, u_decoded=u_decoded, frame_mean=float(st.frame_mean),
                        sigma_u=float(lat.sigma_u), n_lyap=int(st.n_lyap), domain=float(st.ks_cfg["L"]), L=a.L,
                        n_lt=float(a.n_lt), traj=int(w["traj"]), start=int(s))
    print(f"L {a.L}, test window 0 (traj {w['traj']}), {n} steps; u {u.dtype}, decoded {u_decoded.dtype}")


if __name__ == "__main__":
    main()
