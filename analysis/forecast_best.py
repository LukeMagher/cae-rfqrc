"""Closed-loop forecast of the showcase readout on one test window (Fig. 13).

Readout: experiment B task B_L10_c140_q13_s3 (L10, C14, q13, seed 3), training length 4000 LT, leak 0.1, lambda chosen
on validation; the stored W (readouts.npz) is re-run deterministically, nothing is retrained.

    python analysis/forecast_best.py [--window ID]     -> data/analysis/forecast_best.npz

Default window: among the test windows whose truth horizon (cache window_horizons_test.npz, 'discretisation') exceeds
the stored VPT by at least 2 LT, the one whose stored VPT is closest to the readout's median test VPT (a typical case).
Saved: true field, decoded forecast (conserved mean imposed), CAE reconstruction of the truth, latent truth and
forecast, VPT, horizon and the readout's Lyapunov spectrum from result.json.
"""
import argparse
import json

import numpy as np

from common import EXP, out_path, store
import jax

jax.config.update("jax_enable_x64", True)
from pipeline.evaluation import Evaluator  # noqa: E402
from QRC.qrc_SGD_new import QuantumReservoirNetwork  # noqa: E402

TASK, TRAIN_LT, L, CIRC, Q = "B_L10_c140_q13_s3", 4000, 10, 140, 13


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=None)
    a = ap.parse_args()
    st = store("paper")
    cfg = st.cfg
    lat = st.latent(L)
    tdir = EXP / "paper_v2/tasks" / TASK
    task = json.loads((tdir / "task.json").read_text())
    li = task["train_lt"].index(TRAIN_LT)
    z = np.load(tdir / "readouts.npz")
    W, lam, leak = z["W"][li, 0], float(z["lambdas"][li, 0]), float(z["leaks"][0])
    row = [r for r in json.loads((tdir / "result.json").read_text())["rows"] if r["train_lt"] == TRAIN_LT][0]
    v = row["test_vpt_latent_all"]
    vpts = np.asarray(json.loads(v) if isinstance(v, str) else v)
    hz = np.load(st.root / "window_horizons_test.npz")["discretisation"]
    # common clock (analysis/horizon_cap.py): both times counted from the first prediction
    hz_common = (np.round(st.n_lyap * hz) - 1) / st.n_lyap
    ok = np.where(np.round(st.n_lyap * hz) - 1 >= np.round(st.n_lyap * vpts) + 2 * st.n_lyap)[0]
    wid = a.window if a.window is not None else int(ok[np.argmin(np.abs(vpts[ok] - np.median(vpts)))])
    print(f"{TASK} {TRAIN_LT} LT leak {leak} lambda {lam:g}: median VPT {np.median(vpts):.2f}; window {wid} "
          f"stored VPT {vpts[wid]:.2f}, truth horizon {hz_common[wid]:.2f} (from the first prediction)")

    qesn = QuantumReservoirNetwork(1.0, leak, 1, lam, 0, 1, Q, 2 ** Q, L, CIRC, device="cpu", seq_device="cpu",
                                   backend="fast")
    ev = Evaluator(qesn, z["alpha"], lat, cfg, workers=1, log=print)
    wd = [x for x in lat.window_data("test") if x[0]["id"] == wid]
    x_end, _ = ev.washouts(wd, [leak])
    w, U_wash, Y = wd[0]
    Yh, crossed = ev.forecast(ev._put(x_end[wid, leak]), ev._put(W), ev._put(leak), Y, None)
    print("latent threshold crossed at", crossed / st.n_lyap if crossed is not None else None, "LT")
    Ud = lat.decode(Yh).astype(np.float64)
    Ud = Ud - Ud.mean(1, keepdims=True) + st.frame_mean
    s0 = w["start"] + st.n_wash
    U = np.asarray(st.phys("test")[w["traj"], s0:s0 + len(Y)], np.float64)
    Uc = lat.decode(Y).astype(np.float64)
    Uc = Uc - Uc.mean(1, keepdims=True) + st.frame_mean
    les = row["fm_le_qesn"] if "fm_le_qesn" in row else row["le_qesn_all"]
    out = out_path("forecast_best.npz")
    np.savez(out, Y=Y, Yh=Yh, Ud=Ud, U=U, Uc=Uc, vpt_stored=vpts[wid], median=np.median(vpts), window=wid,
             horizon=hz[wid], horizon_common=hz_common[wid], n_lyap=st.n_lyap, sigma=lat.sigma_latent, sigma_u=lat.sigma_u, dt=st.ks_cfg["dt"],
             Lx=st.ks_cfg["L"], leak=leak, lam=lam, train_lt=TRAIN_LT,
             les=np.asarray(json.loads(les) if isinstance(les, str) else les, float))
    print("wrote", out)


if __name__ == "__main__":
    main()
