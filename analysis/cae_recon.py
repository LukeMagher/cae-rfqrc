"""CAE reconstruction error on the test split, raw and with the conserved spatial mean imposed (Fig. 5a).

    python analysis/cae_recon.py        -> data/analysis/cae_recon.json

NRMSE = rms(u_rec - u) / sigma_u over every 25th frame of the 24 test trajectories. The mean-corrected field replaces the decoder's
spatial mean by the conserved frame mean (exact for KS, which conserves the spatial mean).
"""
import json

import numpy as np

from common import out_path, store


def main():
    st = store("paper")
    phys = st.phys("test")
    U = np.asarray(phys[:, ::25], np.float64).reshape(-1, phys.shape[-1])
    out = []
    for L in (6, 8, 10, 12, 20):
        lat = st.latent(L)
        Ud = lat.decode(lat.scaled("test")[:, ::25].reshape(-1, L)).astype(np.float64)
        sig = lat.sigma_u
        Uf = Ud - Ud.mean(1, keepdims=True) + st.frame_mean
        out.append(dict(L=L, nrmse_raw=float(np.sqrt(np.mean((Ud - U) ** 2)) / sig),
                        nrmse_meanfix=float(np.sqrt(np.mean((Uf - U) ** 2)) / sig),
                        mean_offset=float(np.mean(Ud.mean(1)) - st.frame_mean),
                        mae_rel_max=float(np.mean(np.abs(Uf - U)) / np.max(np.abs(U))),
                        max_err_rel=float(np.max(np.abs(Uf - U)) / np.max(np.abs(U)))))
        print(out[-1])
    out_path("cae_recon.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
