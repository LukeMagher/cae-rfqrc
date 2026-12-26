"""L12 closed loops against the ridge lambda, for several input scales s and leak rates (Fig. 8c).

For the seed-0 L12 q12 reservoirs of experiment scale_leak (C14 with s = 0.5, 1, 1.5, 2.5), every (s, leak, lambda)
readout is retrained (2000 LT) and its closed loop x' = (1 - eps) x + eps p(W^T x) is analysed from the first test
washout:
  - Benettin spectrum, 16 exponents, 2000 steps after 400 burn-in; per-block finite-time lambda_1 gives a 95% band
  - n_pos: exponents > 0.005 (the true latent map has two: 0.048 and 0.011); lam5: the 5th exponent (truth -0.188)
  - bounded: a 2000-step closed loop keeps more than 99% of its outputs in [-0.25, 1.25] (the data are in [0, 1])
  - val_vpt: the validation VPT of that readout, read from the scale_leak task (val.npz)

    python analysis/l12_ridge_stability.py [--q 12] [--seed 0]   -> data/analysis/l12_ridge_q{q}_s{seed}.json
"""
import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from common import EXP, config, out_path, store
from pipeline.config import lyap_steps
from pipeline.runner import Experiment, Task, TaskRunner

L = 12
SCALE = {3100: 0.5, 140: 1.0, 3141: 1.5, 3144: 2.5}
LEAKS = [0.1, 0.3, 1.0]
LAMBDAS = [1e-13, 1e-10, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3]
M, N_STEPS, BURN, CP = 16, 2000, 400, 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    Q, SEED = a.q, a.seed
    cfg = config("scale_leak")
    exp = Experiment(cfg, log_file=False)
    st = store("scale_leak")
    latent = st.latent(L)
    latent.prepare()
    runner = TaskRunner(exp, st)
    n_rows = int(2000 * lyap_steps(cfg))
    segs = latent.train_segments(math.ceil(n_rows / st.train_rows_per_traj()))
    wash = latent.window_data("test")[0][1]               # first test window's washout (n_wash, L)
    dt = cfg["ks"]["dt"]
    out, f = {}, out_path(f"l12_ridge_q{Q}_s{SEED}.json")
    for c, s in SCALE.items():
        t0 = time.time()
        tdir = EXP / f"scale_leak/tasks/A_L{L}_c{c}_q{Q}_s{SEED}"
        alpha = np.load(tdir / "readouts.npz")["alpha"]
        va = np.load(tdir / "val.npz")
        tj = json.loads((tdir / "task.json").read_text())
        qesn = runner.make_qesn(Task("A", L, c, Q, SEED, LEAKS, LAMBDAS, [2000]))
        res = qesn.train_segments(segs, alpha, leak_rates=LEAKS, betas=LAMBDAS, n_rows=[n_rows], beta_mode="trace",
                                  verbose=False)
        x0s = np.asarray(qesn.run_washout(alpha, wash, leak_rates=LEAKS))     # (K, N)

        def job(k, b):
            leak, lam = LEAKS[k], LAMBDAS[b]
            W = res.W[0, k, b]
            le, cps, _ = qesn.compute_lyapunov_exponents_xin2_jvp(x0s[k], W, alpha, num_steps=BURN + N_STEPS,
                                                                  num_exponents=M, checkpoint_interval=CP, dt_KS=dt,
                                                                  leak_rate=leak)
            cps = np.asarray(cps)                                      # running mean log-stretch / dt at checkpoints
            S = cps * (np.arange(1, len(cps) + 1) * CP * dt)[:, None]  # cumulative log-stretch
            blocks = np.diff(S, axis=0)[BURN // CP - 1:] / (CP * dt)   # finite-time exponents per block after burn-in
            le = np.sort((S[-1] - S[BURN // CP - 1]) / (N_STEPS * dt))[::-1]
            _, Y = qesn.quantum_closedloop(N_STEPS, x0s[k], W, alpha, leak_rate=leak)
            Y = np.asarray(Y)
            fin = np.all(np.isfinite(Y))
            out_frac = float(np.mean((Y < -0.25) | (Y > 1.25))) if fin else 1.0
            l1b = np.sort(blocks.max(1)) if blocks.size else np.array([np.nan])
            vpt = float(va["vpt"][0, tj["leaks"].index(leak), tj["lambdas"].index(lam)].mean())
            return dict(s=s, leak=leak, lam=lam, les=le.tolist(), lam1=float(le[0]),
                        lam1_band=[float(np.quantile(l1b, 0.025)), float(np.quantile(l1b, 0.975))],
                        n_pos=int((le > 0.005).sum()), excess_pos=float(le[le > 0].sum() - 0.059), lam5=float(le[4]),
                        bounded=bool(fin and out_frac < 0.01), out_frac=out_frac, W_norm=float(np.linalg.norm(W)),
                        val_vpt=vpt)

        with ThreadPoolExecutor(6) as ex:
            futs = {(k, b): ex.submit(job, k, b) for k in range(len(LEAKS)) for b in range(len(LAMBDAS))}
            for (k, b), fu in sorted(futs.items()):
                o = fu.result()
                out[f"s{s:g}_e{o['leak']:g}_lam{o['lam']:.0e}"] = o
                print(f"s {s:<4g} eps {o['leak']:<4g} lam {o['lam']:.0e}: lam1 {o['lam1']:+.3f} n_pos {o['n_pos']} "
                      f"bounded {o['bounded']} val VPT {o['val_vpt']:.2f}", flush=True)
        print(f"  s {s:g}: {time.time() - t0:.0f}s", flush=True)
        f.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
