"""Finite-shot closed-loop forecasts of the showcase readout.

Readout: experiment B task B_L10_c140_q13_s3 (L10, C14, q13, seed 3), 4000 LT of training, leak 0.1, lambda chosen on
validation (as analysis/forecast_best.py). The stored noiseless readout W is used; nothing is retrained.

Only the closed loop is shot-limited. The washout (open loop on the true latent inputs) is exact, as in the test
stage. At every closed-loop step the 2^q probabilities p(u) are replaced by the empirical frequencies of N shots,
    p_hat = Multinomial(N, p) / N,        x' = (1 - eps) x + eps p_hat(x W),        y = x W.
N = inf reproduces the exact (stored) forecasts, which is checked against the stored per-window test VPTs.

Outputs, for every N:
  * test VPT (latent NRMSE > 0.5, as the pipeline) on the 72 test windows, raw and with the historical cap
    min(VPT, h) at the numerical horizon h of each window (cache window_horizons_test.npz, 'discretisation'). The keys
    vpt_capped and vpt_capped_mean of the output hold this historical cap; its mean is 5.3853 LT for exact
    probabilities in the archived file. The paper and Fig. 14 employ the cap with the common clock of
    analysis/horizon_cap.py, which analysis/shot_noise_summary.py computes from the output of this script
    (shot_noise_vpt_capped.json); its mean is 5.3816 LT for exact probabilities;
  * the long-term protocol of the test stage (4 closed loops x 120 LT from test windows 0, 3, 6, 9, first 10 LT
    discarded): per-run stability, pooled latent and physical statistics (pipeline.longterm.longterm_metrics) and the
    stability and statistics gates with the thresholds of pipeline/gated.py. The Lyapunov part of the stability gate
    and the dynamics gate are omitted. The deterministic tangent calculation does not account for random draws.

The exact control has JSON null for shots. The original stored output used the non-standard token Infinity.

    python analysis/shot_noise.py [--shots 1e3 1e4 1e5 1e6 1e7 inf] [--seed 0]  -> data/analysis/shot_noise.json
"""
import argparse
import json
import time

import numpy as np

from common import EXP, out_path, store
import jax

jax.config.update("jax_enable_x64", True)
from pipeline import metrics as M  # noqa: E402
from pipeline.evaluation import Evaluator  # noqa: E402
from pipeline.gated import GATES  # noqa: E402
from pipeline.longterm import longterm_metrics  # noqa: E402
from pipeline.references import long_term_reference2  # noqa: E402
from QRC.qrc_SGD_new import QuantumReservoirNetwork  # noqa: E402

TASK, TRAIN_LT, L, CIRC, Q = "B_L10_c140_q13_s3", 4000, 10, 140, 13


def closed_loop(probs, x0, W, eps, n_steps, shots, rng, target=None, thr=None, sigma=None, margin=None):
    """y_0 = x0 W, then n_steps closed-loop steps. With a target, stops `margin` steps after the latent NRMSE first
    exceeds thr. Returns (Y, index of first crossing or None)."""
    x = np.asarray(x0, np.float64).copy()
    ys, crossed = [x @ W], None
    for n in range(n_steps):
        if target is not None:
            k = len(ys) - 1
            if crossed is None and M.nrmse(target[k:k + 1], ys[-1][None], sigma)[0] > thr:
                crossed = k
            if crossed is not None and k > crossed + margin:
                break
            if len(ys) >= len(target):
                break
        p = np.asarray(probs(ys[-1]), np.float64)
        if np.isfinite(shots):
            p = np.clip(p, 0.0, None)
            p = rng.multinomial(int(shots), p / p.sum()) / shots
        x = (1.0 - eps) * x + eps * p
        ys.append(x @ W)
    Y = np.asarray(ys)
    if target is not None and crossed is None:
        above = np.nonzero(M.nrmse(target[:len(Y)], Y, sigma) > thr)[0]
        crossed = int(above[0]) if above.size else None
    return Y, crossed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", nargs="+", default=["1e3", "1e4", "1e5", "1e6", "1e7", "inf"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    shots_list = [float(s) for s in a.shots]
    if any(not (s == np.inf or (np.isfinite(s) and s >= 1 and s.is_integer())) for s in shots_list):
        ap.error("shots must be positive integers or inf")
    st = store("paper")
    cfg = st.cfg
    lat = st.latent(L)
    tdir = EXP / "paper_v2/tasks" / TASK
    task = json.loads((tdir / "task.json").read_text())
    li = task["train_lt"].index(TRAIN_LT)
    z = np.load(tdir / "readouts.npz")
    W, lam, leak = np.asarray(z["W"][li, 0], np.float64), float(z["lambdas"][li, 0]), float(z["leaks"][0])
    row = [r for r in json.loads((tdir / "result.json").read_text())["rows"] if r["train_lt"] == TRAIN_LT][0]
    v = row["test_vpt_latent_all"]
    vpt_stored = np.asarray(json.loads(v) if isinstance(v, str) else v, np.float64)
    hz = np.load(st.root / "window_horizons_test.npz")["discretisation"]

    qesn = QuantumReservoirNetwork(1.0, leak, 1, lam, 0, 1, Q, 2 ** Q, L, CIRC, device="cpu", seq_device="cpu",
                                   backend="fast")
    ev = Evaluator(qesn, z["alpha"], lat, cfg, workers=1, log=print)
    probs_k, alpha = ev.kern["probs"], ev.alpha_seq
    probs = lambda u: probs_k(alpha, ev._put(u))   # noqa: E731

    wdata = lat.window_data("test")
    x_end, _ = ev.washouts(wdata, [leak])
    n_lyap, thr, sigma = st.n_lyap, ev.thr, lat.sigma_latent
    margin = int(round(cfg["evaluation"]["test_stop_margin_lt"] * n_lyap))
    lt = cfg["evaluation"]["long_term"]
    lt_steps, lt_discard = int(lt["length_lt"] * n_lyap), int(lt["discard_lt"] * n_lyap)
    wpt = st.d["test"]["windows_per_traj"]
    lt_windows = [i * wpt for i in range(lt["n_runs"])]
    ref2 = long_term_reference2(lat)
    fl = ref2["floors"]

    out = {"task": TASK, "train_lt": TRAIN_LT, "leak": leak, "lambda": lam, "q": Q, "L": L, "circuit": CIRC,
           "seed": a.seed, "n_lyap": float(n_lyap), "gates": {k: GATES[k] for k in
           ("w1_run_max", "std_min", "std_max", "outside_max", "latent_w1_factor", "stats_excess", "stats_metrics")},
           "results": []}
    for shots in shots_list:
        t0 = time.perf_counter()
        rng = np.random.default_rng([a.seed, 0 if not np.isfinite(shots) else int(shots)])
        vpt = np.zeros(len(wdata))
        for j, (w, _, Y) in enumerate(wdata):
            Yh, c = closed_loop(probs, x_end[w["id"], leak], W, leak, len(Y) - 1, shots, rng, Y, thr, sigma, margin)
            vpt[j] = (c if c is not None else len(Yh)) / n_lyap
        ids = np.array([w["id"] for w, _, _ in wdata])
        cap = np.minimum(vpt, hz[ids])      # historical cap; analysis/shot_noise_summary.py applies the common clock
        runs = [closed_loop(probs, x_end[wid, leak], W, leak, lt_steps - 1, shots, rng)[0][lt_discard:]
                for wid in lt_windows]
        m = longterm_metrics(runs, lat, ref2, cfg)
        ok = [M.run_is_stable(r, {"w1_max": GATES["w1_run_max"], "std_min": GATES["std_min"],
                                  "std_max": GATES["std_max"], "outside_max": GATES["outside_max"]}) for r in m["runs"]]
        g_stable = bool(all(ok))
        g_stats = g_stable and m.get("lt_w1_latent", np.inf) <= GATES["latent_w1_factor"] * fl["lt_w1_latent_floor_max"]
        excess = {}
        for k in GATES["stats_metrics"]:
            d = m.get(k, np.inf)
            excess[k] = float((d - fl[k + "_cae"]) / fl[k + "_floor_max"])
            g_stats = g_stats and d <= fl[k + "_cae"] + GATES["stats_excess"] * fl[k + "_floor_max"]
        res = {"shots": shots if np.isfinite(shots) else None, "vpt_mean": float(vpt.mean()), "vpt_median": float(np.median(vpt)),
               "vpt_capped_mean": float(cap.mean()), "vpt": vpt.tolist(), "vpt_capped": cap.tolist(),
               "runs_stable": [bool(o) for o in ok], "G_stable_no_le": g_stable, "G_stats": bool(g_stats),
               "excess_in_sampling_floors": excess,
               "lt": {k: v for k, v in m.items() if k != "runs" and np.isscalar(v)},
               "seconds": time.perf_counter() - t0}
        if not np.isfinite(shots):
            res["max_abs_diff_vs_stored_vpt"] = float(np.max(np.abs(vpt - vpt_stored)))
        out["results"].append(res)
        print(f"shots {shots:g}: VPT mean {vpt.mean():.2f} (historical cap {cap.mean():.2f}), stable {g_stable}, "
              f"stats {bool(g_stats)}, {res['seconds']:.0f}s"
              + (f", max |VPT - stored| {res['max_abs_diff_vs_stored_vpt']:.2e}" if not np.isfinite(shots) else ""),
              flush=True)
        path = out_path("shot_noise.json")
        path.write_text(json.dumps(out, indent=1, default=float, allow_nan=False))
    print("wrote", path)


if __name__ == "__main__":
    main()
