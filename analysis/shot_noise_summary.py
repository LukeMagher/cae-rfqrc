"""Values plotted in the finite-sampling figure and quoted in the text.

Input: data/analysis/shot_noise.json (analysis/shot_noise.py; per-window latent VPTs of the readout
B_L10_c140_q13_s3, 4000 LT, leak 0.1, trained on exact probabilities; 72 test windows; one multinomial realization
per window and number of measurements; exact washout) and the numerical horizons of the cache
(window_horizons_test.npz, 'discretisation'). No forecast is rerun.

The VPTs are capped at each window's numerical horizon with the common clock of analysis/horizon_cap.py (both times
counted from the first prediction, integer steps). The historical cap (min(VPT, h), analysis/shot_noise.py) is kept
for comparison. The same capping is applied to the sampled forecasts and to the exact-probability control.

    python analysis/shot_noise_summary.py      -> data/analysis/shot_noise_vpt_capped.json
"""
import json

import numpy as np

from common import OUT, out_path
from horizon_cap import N_LYAP, cap_common, cap_historical, horizons, steps


def main():
    src = OUT / "shot_noise.json"
    d = json.loads(src.read_text())
    h = horizons()
    out = {"source": "data/analysis/shot_noise.json (analysis/shot_noise.py)", "task": d["task"],
           "train_lt": d["train_lt"], "leak": d["leak"], "lambda": d["lambda"], "q": d["q"], "L": d["L"],
           "circuit": d["circuit"], "sampling_seed": d["seed"], "n_windows": None,
           "realizations_per_window_and_count": 1, "n_lyap": N_LYAP,
           "cap": "common clock: min(round(82 VPT), round(82 h) - 1) / 82 (analysis/horizon_cap.py)",
           "one_step_lt": 1.0 / N_LYAP, "results": []}
    for r in d["results"]:
        v = np.asarray(r["vpt"], float)
        out["n_windows"] = int(v.size)
        ex = r["shots"] is None or (isinstance(r["shots"], float) and np.isinf(r["shots"]) and r["shots"] > 0)
        c_new, reach = cap_common(v, h)
        c_old, _ = cap_historical(v, h)
        assert np.allclose(c_old, r["vpt_capped"]), "historical cap does not reproduce shot_noise.json"
        k = steps(v)
        rng = np.random.default_rng(0)
        boot = np.array([c_new[rng.integers(0, v.size, v.size)].mean() for _ in range(4000)])
        out["results"].append({
            # exact control: JSON null (current) or Infinity (archived); written as null
            "shots": None if ex else r["shots"], "label": "exact probabilities" if ex else f"{r['shots']:.0e}",
            "vpt_capped_mean": float(c_new.mean()), "vpt_capped_mean_historical": float(c_old.mean()),
            "vpt_raw_mean": float(v.mean()), "vpt_capped_median": float(np.median(c_new)),
            "vpt_capped_min": float(c_new.min()), "vpt_capped_max": float(c_new.max()),
            "vpt_capped_q25": float(np.quantile(c_new, 0.25)), "vpt_capped_q75": float(np.quantile(c_new, 0.75)),
            "vpt_capped_mean_boot95_windows": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
            "steps_min": int(k.min()), "steps_max": int(k.max()),
            "n_windows_one_step": int((k == 1).sum()), "n_windows_reaching_horizon": int(reach.sum()),
            "stability_criterion_runs_stable": r["runs_stable"], "G_stats": r["G_stats"],
            "vpt_capped": c_new.round(6).tolist()})
    p = out_path("shot_noise_vpt_capped.json")
    p.write_text(json.dumps(out, indent=1))
    for x in out["results"]:
        print(f"{x['label']:>20}: capped mean {x['vpt_capped_mean']:.5f} (historical {x['vpt_capped_mean_historical']:.5f},"
              f" raw {x['vpt_raw_mean']:.5f}), median {x['vpt_capped_median']:.4f}, range {x['vpt_capped_min']:.4f}-"
              f"{x['vpt_capped_max']:.4f}, boot95 {np.round(x['vpt_capped_mean_boot95_windows'], 4)}, steps "
              f"{x['steps_min']}-{x['steps_max']}, one-step windows {x['n_windows_one_step']}, reach horizon "
              f"{x['n_windows_reaching_horizon']}")
    print("wrote", p)


if __name__ == "__main__":
    main()
