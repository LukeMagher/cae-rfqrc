"""Latent and physical VPTs of the Fig. 13 readout on all 72 test windows, with and without the conserved mean imposed.

Readout: test B task B_L10_c140_q13_s3, 4000 LT, leak 0.1 (as analysis/forecast_best.py). The stored W is re-run
deterministically with the test-stage protocol (exact washout, closed loop stopped test_stop_margin_lt after the latent
crossing); nothing is retrained. For each window:
  latent       NRMSE of the latent state (pipeline definition), checked against the stored test.pkl;
  physical_raw NRMSE of the decoder output against the true field (the pipeline's vpt_physical, checked);
  physical_mi  NRMSE of the decoder output with the mean imposed, Eq. (9) of the paper, as in Fig. 13.
Capped values use the common clock of analysis/horizon_cap.py.

    python analysis/forecast_best_windows.py      -> data/analysis/forecast_best_windows.json
"""
import json
import pickle
import time

import numpy as np

from common import EXP, out_path, store
import jax

jax.config.update("jax_enable_x64", True)
from pipeline import metrics as M  # noqa: E402
from pipeline.evaluation import Evaluator  # noqa: E402
from QRC.qrc_SGD_new import QuantumReservoirNetwork  # noqa: E402
from horizon_cap import cap_common, horizons  # noqa: E402

TASK, TRAIN_LT, L, CIRC, Q = "B_L10_c140_q13_s3", 4000, 10, 140, 13


def main():
    t0 = time.perf_counter()
    st = store("paper")
    cfg = st.cfg
    lat = st.latent(L)
    tdir = EXP / "paper_v2/tasks" / TASK
    task = json.loads((tdir / "task.json").read_text())
    li = task["train_lt"].index(TRAIN_LT)
    z = np.load(tdir / "readouts.npz")
    W, lam, leak = z["W"][li, 0], float(z["lambdas"][li, 0]), float(z["leaks"][0])
    with open(tdir / "test.pkl", "rb") as f:
        stored = pickle.load(f)["results"][(li, 0)]
    qesn = QuantumReservoirNetwork(1.0, leak, 1, lam, 0, 1, Q, 2 ** Q, L, CIRC, device="cpu", seq_device="cpu",
                                   backend="fast")
    ev = Evaluator(qesn, z["alpha"], lat, cfg, workers=1, log=print)
    wdata = lat.window_data("test")
    x_end, _ = ev.washouts(wdata, [leak])
    margin = int(round(cfg["evaluation"]["test_stop_margin_lt"] * st.n_lyap))
    phys = st.phys("test")
    nl, thr = st.n_lyap, ev.thr
    out = {k: np.zeros(len(wdata)) for k in ("latent", "physical_raw", "physical_mi")}
    for j, (w, _, Y) in enumerate(wdata):
        Yh, crossed = ev.forecast(ev._put(x_end[w["id"], leak]), ev._put(W), ev._put(leak), Y, margin)
        n = len(Yh)
        out["latent"][j] = ev._vpt(crossed, n, st.horizon("test"))[0]
        Ud = lat.decode(Yh).astype(np.float64)
        s = w["start"] + st.n_wash
        U = np.asarray(phys[w["traj"], s:s + n], np.float64)
        out["physical_raw"][j] = M.vpt_from_error(M.nrmse(U, Ud, lat.sigma_u), thr, nl)[0]
        Um = Ud - Ud.mean(1, keepdims=True) + st.frame_mean
        out["physical_mi"][j] = M.vpt_from_error(M.nrmse(U, Um, lat.sigma_u), thr, nl)[0]
    chk = {"max_abs_diff_latent_vs_stored": float(np.max(np.abs(out["latent"] - np.asarray(stored["vpt_latent"])))),
           "max_abs_diff_physical_raw_vs_stored": float(np.max(np.abs(out["physical_raw"]
                                                                     - np.asarray(stored["vpt_physical"]))))}
    h = horizons()
    res = {"task": TASK, "train_lt": TRAIN_LT, "leak": leak, "lambda": lam, "checks": chk, "per_window": {}, "mean": {},
           "seconds": None}
    for k, v in out.items():
        c, _ = cap_common(v, h)
        res["per_window"][k] = v.round(6).tolist()
        res["mean"][k] = {"raw": float(v.mean()), "capped_common_clock": float(c.mean())}
    for a, b in (("physical_raw", "latent"), ("physical_mi", "latent"), ("physical_mi", "physical_raw")):
        d = out[a] - out[b]
        res["mean"][f"{a}_minus_{b}"] = {"mean": float(d.mean()), "max_abs": float(np.abs(d).max()),
                                          "n_abs_gt_0.2": int((np.abs(d) > 0.2).sum()), "n_equal": int((d == 0).sum())}
    res["seconds"] = time.perf_counter() - t0
    p = out_path("forecast_best_windows.json")
    p.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "per_window"}, indent=1))
    print("wrote", p)


if __name__ == "__main__":
    main()
