"""Long-term physical statistics of the experiment-A headline readouts (L8: C13 q13, L10: C14 q13; leak 0.1;
seeds 0-2), the truth and the CAE reconstructions (Fig. 10).

    python analysis/longterm_stats.py       -> data/analysis/longterm_stats.npz

QESN: the 4 x 120 LT closed loops stored by `python -m pipeline longterm` (experiments/paper_v2/derived/lt, every 4th
step), decoded with the conserved mean imposed. Truth: the test split (24 trajectories, every 4th step after the
washout). CAE: decode(encode(truth)), the best any latent model can do. Statistics: PDF of u, joint PDF of
(u_x, u_xx) band-limited to k <= 10, time-averaged energy spectrum of modes 1..16.
"""
import json

import numpy as np

from common import EXP, out_path, store
from pipeline import metrics as M

HEAD = {8: ("A_L8_c130_q13_s{}", 0.1), 10: ("A_L10_c140_q13_s{}", 0.1)}
UB = np.linspace(-3.5, 3.5, 71)
JX, JY = np.linspace(-4, 4, 61), np.linspace(-8, 8, 61)


def stats(U, Lx):
    Ux, Uxx = M._spectral_derivatives(U, Lx)
    hu, _ = np.histogram(U.ravel(), bins=UB, density=True)
    hj, _, _ = np.histogram2d(Ux.ravel(), Uxx.ravel(), bins=(JX, JY))
    spec = np.mean(np.abs(np.fft.rfft(U, axis=1)[:, 1:17]) ** 2, axis=0) / U.shape[1] ** 2
    return hu, hj / hj.sum(), spec


def mean_fixed(U, c):
    return U - U.mean(1, keepdims=True) + c


def main():
    st = store("paper")
    Lx = st.ks_cfg["L"]
    phys = st.phys("test")
    U = np.asarray(phys[:, st.n_wash::4], np.float64).reshape(-1, phys.shape[-1])
    out = {"u_edges": UB, "jx": JX, "jy": JY}
    out["truth_u"], out["truth_j"], out["truth_spec"] = stats(U, Lx)
    for L, (pat, leak) in HEAD.items():
        lat = st.latent(L)
        Z = lat.scaled("test")[:, st.n_wash::4].reshape(-1, L)
        Uc = mean_fixed(lat.decode(Z).astype(np.float64), st.frame_mean)
        out[f"cae{L}_u"], out[f"cae{L}_j"], out[f"cae{L}_spec"] = stats(Uc, Lx)
        Q = []
        for s in range(3):
            tid = pat.format(s)
            z = np.load(EXP / f"paper_v2/derived/lt/{tid}.npz", allow_pickle=True)
            leaks = sorted(r["leak"] for r in json.loads((EXP / f"paper_v2/tasks/{tid}/result.json").read_text())["rows"])
            Q.append(z["traj"][leaks.index(leak)].reshape(-1, L))
        Ud = mean_fixed(lat.decode(np.concatenate(Q).astype(np.float64)).astype(np.float64), st.frame_mean)
        out[f"qesn{L}_u"], out[f"qesn{L}_j"], out[f"qesn{L}_spec"] = stats(Ud, Lx)
        print(f"L{L}: QESN frames {len(Ud)}, truth {len(U)}")
    np.savez(out_path("longterm_stats.npz"), **out)


if __name__ == "__main__":
    main()
