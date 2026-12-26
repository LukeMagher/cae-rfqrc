"""Common clock for the valid prediction time (VPT) and the numerical horizon.

Two clocks exist in the stored data:
  * VPT (pipeline/metrics.py vpt_from_error, pipeline/evaluation.py _vpt): index k of the first predicted latent state
    whose NRMSE exceeds 0.5, divided by N_lyap = 82. The first predicted state (one time step after the last washout
    row) has k = 0. Stored rounded to 4 decimals (pipeline/runner.py, test_vpt_latent_all).
  * Numerical horizon (pipeline/references.py window_horizons, cache window_horizons_test.npz, 'discretisation'):
    time from the LAST WASHOUT ROW, sampled every grid_dt = 0.5 = 2 time steps. A horizon h corresponds to m = 82 h
    (an even integer) time steps after the last washout row, i.e. to the predicted state with index m - 1.
The historical calculation (analysis/make_figures.py training(); analysis/shot_noise.py; Fig. 13 numbers) used
min(VPT, h) and "past the horizon" = VPT > h on the rounded floats, i.e. a one-step offset between the two clocks and
an inconsistent treatment of the equality VPT = h (decided by the 4th-decimal rounding of the VPT).

Corrected convention (this module): both times are counted from the first prediction, in integer steps,
    k_vpt = round(82 VPT),   k_h = round(82 h) - 1,
    capped VPT = min(k_vpt, k_h) / 82,     a forecast reaches the horizon if k_vpt >= k_h.
The original data files are not modified. In horizon_cap_summary.json, the key that starts with "fig14_readout" keeps
its stored name; it refers to the readout of Fig. 13 of the paper.

    python analysis/horizon_cap.py      -> data/analysis/horizon_cap_testB.csv, data/analysis/horizon_cap_summary.json
"""
import json

import numpy as np

N_LYAP = 82


def steps(t_lt, n_lyap=N_LYAP):
    return np.rint(np.asarray(t_lt, float) * n_lyap).astype(int)


def cap_common(vpt_lt, h_lt, n_lyap=N_LYAP):
    """(capped VPT in LT, reached flag) with both times counted from the first prediction (integer steps)."""
    kv, kh = steps(vpt_lt, n_lyap), steps(h_lt, n_lyap) - 1
    return np.minimum(kv, kh) / n_lyap, kv >= kh


def cap_historical(vpt_lt, h_lt):
    """The historical calculation: min(VPT, h) and VPT > h on the stored floats."""
    v, h = np.asarray(vpt_lt, float), np.asarray(h_lt, float)
    return np.minimum(v, h), v > h


def horizons():
    from common import cache_dir
    return np.load(cache_dir() / "window_horizons_test.npz")["discretisation"]


def main():
    import pandas as pd
    from common import out_path, rows
    h = horizons()
    d = rows("paper_v2")
    b = d[d.stage == "B"].copy()
    W = np.vstack(b.win.to_list())
    c_old, r_old = cap_historical(W, h)
    c_new, r_new = cap_common(W, h)
    b["raw"], b["cap_old"], b["cap_new"] = W.mean(1), c_old.mean(1), c_new.mean(1)
    b["reach_old"], b["reach_new"] = r_old.mean(1), r_new.mean(1)
    keys = ["L", "circuit", "leak", "train_lt"]
    per_seed = b[keys + ["seed", "raw", "cap_old", "cap_new", "reach_old", "reach_new"]].sort_values(keys + ["seed"])
    per_seed.to_csv(out_path("horizon_cap_testB_per_readout.csv"), index=False)
    t = b.groupby(keys).agg(raw=("raw", "mean"), cap_old=("cap_old", "mean"), cap_new=("cap_new", "mean"),
                            reach_old_pct=("reach_old", lambda x: 100 * x.mean()),
                            reach_new_pct=("reach_new", lambda x: 100 * x.mean())).reset_index()
    t.to_csv(out_path("horizon_cap_testB.csv"), index=False)
    pd.set_option("display.width", 200)
    print(t.round(4).to_string(index=False))

    def contrasts(col):
        g = t.set_index(keys)[col]
        cfgs = [(8, 130, 0.1), (8, 130, 0.2), (10, 110, 0.1), (10, 140, 0.1)]
        gain = {str(c): float(g[c + (2000.0,)] - g[c + (250.0,)]) for c in cfgs}
        dbl = {str(c): float(g[c + (4000.0,)] - g[c + (2000.0,)]) for c in cfgs}
        l10_l8 = {}
        for T in (250.0, 500.0, 1000.0, 2000.0, 3000.0, 4000.0):
            v10 = [g[(10, 110, 0.1, T)], g[(10, 140, 0.1, T)]]
            v8 = [g[(8, 130, 0.1, T)], g[(8, 130, 0.2, T)]]
            l10_l8[str(T)] = [float(min(v10) - max(v8)), float(max(v10) - min(v8))]
        c11_c14 = {str(T): float(abs(g[(10, 110, 0.1, T)] - g[(10, 140, 0.1, T)]))
                   for T in (250.0, 500.0, 1000.0, 2000.0, 3000.0, 4000.0)}
        return {"gain_250_to_2000": gain, "gain_2000_to_4000": dbl, "L10_minus_L8_range": l10_l8,
                "abs_C11_minus_C14": c11_c14}

    s3 = b[(b.L == 10) & (b.circuit == 140) & (b.seed == 3) & (b.train_lt == 4000.0)].iloc[0]
    summ = {"convention": "k_vpt = round(82 VPT), k_h = round(82 h) - 1; capped = min(k_vpt, k_h)/82; reach: k_vpt >= k_h",
            "historical": contrasts("cap_old"), "common_clock": contrasts("cap_new"),
            "reach_pct": {f"L{int(r.L)}_c{int(r.circuit)}_eps{r.leak}_T{int(r.train_lt)}":
                          {"historical": round(r.reach_old_pct, 2), "common_clock": round(r.reach_new_pct, 2)}
                          for r in t.itertuples()},
            "fig14_readout_B_L10_c140_q13_s3_4000LT": {"raw": float(s3.raw), "cap_historical": float(s3.cap_old),
                                                        "cap_common_clock": float(s3.cap_new)},
            "horizon_censored_windows": int(np.load(__import__("common").cache_dir() / "window_horizons_test.npz")
                                            ["discretisation_censored"].sum())}
    out_path("horizon_cap_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
