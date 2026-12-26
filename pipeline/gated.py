"""Gated evaluation report: the stability, statistics and dynamics gates of every tested readout.

Principles
* **No outcome filtering.** Every tested readout is kept for every analysis. Short-term skill (VPT) is defined
  for every readout; long-term behaviour is reported as separate outcomes (stability, statistics, dynamics).
* **Gates, not composite ranks.** Each readout gets three pass/fail gates, evaluated in this order:
    G_stable  every long-term closed loop stays on the attractor (finite, per-run latent W1 <= w1_run_max,
              std ratio within [std_min, std_max], fraction outside the training box <= outside_max) and the
              Lyapunov run is bounded (LE1 <= le1_max, KY below the number of computed exponents);
    G_stats   (needs G_stable) pooled latent W1 <= latent_w1_factor x its sampling floor (max over groups), and
              each physical statistic exceeds the CAE floor by at most stats_excess x its sampling floor;
    G_dyn     (needs G_stable) LE1 and KY inside the 95% finite-time band of the *fixed-mean physical* KS
              spectrum (references.ks_lyapunov_reference_fixed_mean) at the QESN horizon.
  PASS = G_stable and G_stats and G_dyn. A configuration is summarised by its VPT over all readouts, its
  stability / pass rates over seeds, and its VPT among passing readouts.
* **Window-paired statistics.** About 60% of per-window VPT variance is the test window itself (its local
  instability), so uncertainties come from a cluster bootstrap over windows and seeds, contrasts are paired on
  identical windows, and VPT is also reported normalised by a per-window truth horizon
  (references.window_horizons; "discretisation" by default: stored dt=0.25 truth vs a dt=0.05 re-integration, which tracks window difficulty best and is never censored).
* **Selection stays validation-only.** Headline configurations are chosen on validation VPT; gate results are
  reported for them, never used to choose them.

Inputs: summary/stage_{A,B,D}.csv, tasks/*/test.pkl (Lyapunov checkpoints), derived/lt/*.npz (pipeline.longterm).
Outputs in summary/gated/: readouts.csv, scorecard_<stage>.csv, marginals_A.csv, contrasts_A.csv,
variance_A.csv (only if stage A forms a complete grid, see complete_grid), tables, ablation_D.csv, scaling_B.csv,
report.md.
    python -m pipeline gated --config pipeline/configs/paper.yaml
"""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.lyapunov import blocks_from_checkpoints, compare_spectra
from pipeline import references as R
from pipeline import metrics as M

GATES = {
    "w1_run_max": 1.0, "std_min": 0.5, "std_max": 2.0, "outside_max": 0.01, "le1_max": 1.0,
    "latent_w1_factor": 2.0, "stats_excess": 3.0,
    "stats_metrics": ["lt2_w1_u", "lt2_w1_energy", "lt2_spectrum_err", "lt2_hellinger_joint"],
    "band": 0.95, "horizon": "discretisation", "n_boot": 2000, "seed": 1,
}
FACTORS = ["L", "circuit", "q", "leak"]
# Name in the paper of stage A of each configuration (README.md); the grid of scale_leak.yaml is test S.
PAPER_TEST_OF_STAGE_A = {"paper_v2": "A", "scale_leak": "S"}
# Columns of the report tables that hold labels (latent dimension, circuit identifier, number of qubits, seed, level
# of a factor). Their whole-number values are printed as exact integers.
LABEL_COLUMNS = ("L", "circuit", "q", "seed", "level", "a", "b", "vs")


# --------------------------------------------------------------------------- per-readout table
def _derived(exp_dir):
    out = {}
    for f in sorted((Path(exp_dir) / "derived" / "lt").glob("*.npz")):
        for m in json.loads(str(np.load(f)["metrics"])):
            out[f.stem, int(m["n_rows"]), float(m["leak"])] = m
    return out


def _test_results(tdir):
    with open(tdir / "test.pkl", "rb") as f:
        return pickle.load(f)["results"]


def _lt_from_test(res, n_rows_by_index, leaks):
    """v2 long-term metrics computed by the test stage itself."""
    return {(n_rows_by_index[i], float(leaks[k])): r["lt_v2"] for (i, k), r in res.items() if "lt_v2" in r}


def _le_fixed_mean(res, n_rows_by_index, leaks, ref, cfg):
    les = cfg["evaluation"]["les"]
    dt = float(cfg["ks"]["dt"])
    out = {}
    for (i, k), r in res.items():
        cps = r.get("le_checkpoints")
        if cps is None:
            continue
        blocks = blocks_from_checkpoints(cps)[les["burn_in_steps"] // les["block_steps"]:]
        if not np.all(np.isfinite(blocks)):
            out[n_rows_by_index[i], float(leaks[k])] = {"fm_le1_in_band": 0, "fm_ky_in_band": 0}
            continue
        c = compare_spectra(blocks, les["block_steps"] * dt, ref["logs"], float(ref["T"]))
        n = len(c["le_in_band"])
        out[n_rows_by_index[i], float(leaks[k])] = {
            "fm_le1_in_band": c["le1_in_band"], "fm_le1_pct": c["le1_pct"], "fm_le1_rel_err": c["le1_rel_err"],
            "fm_ky": c["ky_qesn"], "fm_ky_ref": c["ky_ref"], "fm_ky_in_band": c["ky_in_band"], "fm_ky_pct": c["ky_pct"],
            "fm_le_in_band_frac": c["le_in_band_frac"],
            "fm_le_tail_err": float(np.mean(np.abs(np.array(c["le_qesn"][4:n]) - np.array(c["le_ref"][4:n])))) if n > 4 else np.nan,
            "fm_le_qesn": json.dumps(np.round(c["le_qesn"][:n], 5).tolist()),
            "le_n_exponents": len(c["le_qesn"])}
    return out


def build_readouts(exp_dir, cfg, store, stages=("A", "B", "D"), gates=GATES, log=print):
    exp_dir = Path(exp_dir)
    S = exp_dir / "summary"
    ref_le = R.ks_lyapunov_reference_fixed_mean(store, log=log)
    hz = R.window_horizons(store, "test")
    h = np.asarray(hz[gates["horizon"]], dtype=np.float64)
    der = _derived(exp_dir)
    n_lyap = store.n_lyap
    floors = {}
    frames = []
    for st in stages:
        p = S / f"stage_{st}.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        df["n_rows"] = (df.train_lt * n_lyap).round().astype(int)
        for L in df.L.unique():
            if L not in floors:
                floors[L] = R.long_term_reference2(store.latent(int(L)))["floors"]
        le_rows = {}
        for tid, g in df.groupby("task_id"):
            spec = json.loads((exp_dir / "tasks" / tid / "task.json").read_text())
            nr = [int(round(t * n_lyap)) for t in spec["train_lt"]]
            res = _test_results(exp_dir / "tasks" / tid)
            le_rows.update({(tid,) + k: v for k, v in _le_fixed_mean(res, nr, spec["leaks"], ref_le, cfg).items()})
            for k, v in _lt_from_test(res, nr, spec["leaks"]).items():
                der.setdefault((tid,) + k, v)                     # derived/lt (re-run) takes precedence
        extra = []
        for _, r in df.iterrows():
            key = (r.task_id, int(r.n_rows), float(r.leak))
            e = dict(le_rows.get(key, {}))
            d = der.get(key)
            e["has_longterm"] = int(d is not None)
            if d is not None:
                runs = d["runs"]
                ok = [M.run_is_stable(x, {"w1_max": gates["w1_run_max"], "std_min": gates["std_min"],
                                          "std_max": gates["std_max"], "outside_max": gates["outside_max"]}) for x in runs]
                e["p_stable_runs"] = float(np.mean(ok))
                e["runs_stable"] = int(all(ok))
                for k2 in ("lt_w1_latent", *gates["stats_metrics"], "lt2_w1_ux", "lt2_w1_uxx", "repro_dw1"):
                    e["d_" + k2] = d.get(k2, np.nan)
            extra.append(e)
        ex = pd.DataFrame(extra)
        need = ["p_stable_runs", "runs_stable", "fm_le1_in_band", "fm_ky_in_band", "fm_le1_rel_err", "fm_ky",
                "fm_le_tail_err", "le_n_exponents"] + ["d_" + k2 for k2 in ("lt_w1_latent", *gates["stats_metrics"],
                                                                            "lt2_w1_ux", "lt2_w1_uxx", "repro_dw1")]
        for c in need:
            if c not in ex:
                ex[c] = np.nan
        df = pd.concat([df.reset_index(drop=True), ex], axis=1)
        # gates
        fl = df.L.map(floors)
        n_exp = df["le_n_exponents"].fillna(8) if "le_n_exponents" in df else 8
        le_ok = (df.le1_qesn <= gates["le1_max"]) & (df.ky_qesn < n_exp)
        df["G_stable"] = ((df.runs_stable == 1) & le_ok).astype(int)
        lat_ok = df.d_lt_w1_latent <= gates["latent_w1_factor"] * fl.map(lambda f: f["lt_w1_latent_floor_max"])
        phys_ok = np.ones(len(df), bool)
        for m in gates["stats_metrics"]:
            lim = fl.map(lambda f, m=m: f[m + "_cae"] + gates["stats_excess"] * f[m + "_floor_max"])
            df[f"x_{m}"] = (df["d_" + m] - fl.map(lambda f, m=m: f[m + "_cae"])) / fl.map(lambda f, m=m: f[m + "_floor_max"])
            phys_ok &= (df["d_" + m] <= lim).to_numpy()
        df["G_stats"] = ((df.G_stable == 1) & lat_ok & phys_ok).astype(int)
        df["G_dyn"] = ((df.G_stable == 1) & (df.fm_le1_in_band == 1) & (df.fm_ky_in_band == 1)).astype(int)
        df["PASS"] = (df.G_stats & df.G_dyn).astype(int)
        # VPT normalised per window
        W = np.vstack(df.test_vpt_latent_all.apply(lambda s: np.array(json.loads(s), float)).values)
        df["vpt_norm"] = (W / h[None, :]).mean(1)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out.attrs["horizon"] = h
    return out


# --------------------------------------------------------------------------- statistics helpers
def window_matrix(df):
    return np.vstack(df.test_vpt_latent_all.apply(lambda s: np.array(json.loads(s), float)).values)


def cluster_boot(Mseed, n_boot, rng):
    """Mseed: (n_seeds, n_windows) means; bootstrap over seeds and windows -> (lo, hi) of the grand mean."""
    ns, nw = Mseed.shape
    b = np.empty(n_boot)
    for i in range(n_boot):
        s = rng.integers(0, ns, ns); w = rng.integers(0, nw, nw)
        b[i] = Mseed[np.ix_(s, w)].mean()
    return np.quantile(b, [0.025, 0.975])


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; hw = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - hw, c + hw)


def marginals(df, factors=FACTORS, gates=GATES):
    rng = np.random.default_rng(gates["seed"])
    rows = []
    for f in factors:
        for lvl, g in df.groupby(f):
            Mw = window_matrix(g)
            Ms = np.vstack([Mw[(g.seed == s).to_numpy()].mean(0) for s in sorted(g.seed.unique())])
            lo, hi = cluster_boot(Ms, gates["n_boot"], rng)
            r = {"factor": f, "level": lvl, "n": len(g), "vpt": Mw.mean(), "vpt_lo": lo, "vpt_hi": hi,
                 "vpt_norm": g.vpt_norm.mean()}
            for gname in ("G_stable", "G_stats", "G_dyn", "PASS"):
                k = int(g[gname].sum()); r[gname] = k / len(g); r[gname + "_lo"], r[gname + "_hi"] = wilson(k, len(g))
            rows.append(r)
    return pd.DataFrame(rows)


def contrasts(df, factors=FACTORS, gates=GATES):
    """Paired level-vs-level differences of per-window VPT, matched on all other factors and seed;
    bootstrap over windows (blocks matched exactly)."""
    rng = np.random.default_rng(gates["seed"])
    rows = []
    for f in factors:
        others = [x for x in FACTORS + ["seed"] if x != f]
        levels = sorted(df[f].unique())
        for a in levels:
            for b in levels:
                if not a < b:
                    continue
                A = df[df[f] == a].set_index(others); Bd = df[df[f] == b].set_index(others)
                idx = A.index.intersection(Bd.index)
                if not len(idx):
                    continue
                D = window_matrix(Bd.loc[idx].reset_index()) - window_matrix(A.loc[idx].reset_index())
                dw = D.mean(0)
                boot = np.array([dw[rng.integers(0, len(dw), len(dw))].mean() for _ in range(gates["n_boot"])])
                rows.append({"factor": f, "a": a, "b": b, "n_pairs": len(idx), "diff_b_minus_a": dw.mean(),
                             "ci_lo": np.quantile(boot, 0.025), "ci_hi": np.quantile(boot, 0.975),
                             "frac_b_better": float(np.mean(D.mean(1) > 0)),
                             "d_stable": float(Bd.loc[idx].G_stable.mean() - A.loc[idx].G_stable.mean())})
    return pd.DataFrame(rows)


def complete_grid(df, factors=FACTORS):
    """True if the readouts form a complete grid: every combination of the observed levels of the factors and of the
    seed has the same, non-zero number of readouts."""
    cols = list(factors) + ["seed"]
    if not len(df):
        return False
    n = df.groupby(cols).size()
    return len(n) == int(np.prod([df[c].nunique() for c in cols])) and n.nunique() == 1


def variance_decomposition(df, factors=FACTORS):
    """Balanced ANOVA on per-window VPT (readout x window). Requires the full crossed design (no filtering),
    so the sums of squares are orthogonal and the shares add up to 1. On an incomplete grid (complete_grid) the
    terms are not orthogonal and the residual, which is computed by subtraction, has no meaning: ValueError."""
    if not complete_grid(df, factors):
        cols = list(factors) + ["seed"]
        raise ValueError(f"the balanced variance decomposition needs a complete grid: {len(df)} readouts for "
                         f"{int(np.prod([df[c].nunique() for c in cols]))} combinations of the levels of "
                         f"{', '.join(cols)}")
    Mw = window_matrix(df)
    long = df[factors + ["seed"]].loc[df.index.repeat(Mw.shape[1])].reset_index(drop=True)
    long["window"] = np.tile(np.arange(Mw.shape[1]), len(df))
    y = Mw.ravel(); long["y"] = y
    mu = y.mean(); sst = ((y - mu) ** 2).sum()
    terms = [[f] for f in factors + ["seed", "window"]] + \
            [[a, b] for i, a in enumerate(factors) for b in factors[i + 1:]] + [["L", "window"]]
    rows, used = [], 0.0
    eff = {}
    for t in terms:
        m = long.groupby(t).y.transform("mean").to_numpy()
        if len(t) == 1:
            e = m - mu
        else:
            e = m - eff[(t[0],)] - eff[(t[1],)] - mu
        eff[tuple(t)] = e
        ss = float((e ** 2).sum()); used += ss
        rows.append({"term": " x ".join(t), "eta2": ss / sst})
    rows.append({"term": "residual (higher order)", "eta2": 1 - used / sst})
    return pd.DataFrame(rows)


def scorecard(df, by=("stage", "L", "circuit", "q", "leak", "train_lt")):
    rows = []
    for key, g in df.groupby(list(by)):
        Mw = window_matrix(g)
        p = g[g.PASS == 1]
        rows.append({**dict(zip(by, key)), "n_seeds": len(g), "val_vpt": g.val_vpt_mean.mean(),
                     "vpt": Mw.mean(), "vpt_seed_sd": g.test_vpt_latent_mean.std(ddof=1) if len(g) > 1 else np.nan,
                     "vpt_physical": g.test_vpt_physical_mean.mean(), "vpt_norm": g.vpt_norm.mean(),
                     "stable_rate": g.G_stable.mean(), "p_stable_runs": g.p_stable_runs.mean(),
                     "stats_rate": g.G_stats.mean(), "dyn_rate": g.G_dyn.mean(), "pass_rate": g.PASS.mean(),
                     "vpt_if_pass": p.test_vpt_latent_mean.mean() if len(p) else np.nan,
                     "le1_rel_err_fm": g.fm_le1_rel_err.median(), "ky_fm": g.fm_ky.median(),
                     "le_tail_err_fm": g.fm_le_tail_err.median(),
                     "w1_latent_x_floor": g.d_lt_w1_latent.median(),
                     "spectrum_excess": g.x_lt2_spectrum_err.median(), "joint_excess": g.x_lt2_hellinger_joint.median()})
    return pd.DataFrame(rows)


def _fmt(v, floatfmt=3, label=False):
    """One floating-point cell of a report table: `floatfmt` significant digits, an empty cell for a missing value.
    A whole number of a label column is printed as an exact integer, because rounding would merge the circuit
    identifiers 3140 to 3144."""
    if pd.isna(v):
        return ""
    if label and np.isfinite(v) and float(v).is_integer():
        return str(int(v))
    return f"{v:.{floatfmt}g}"


def _md(df, floatfmt=3, labels=LABEL_COLUMNS):
    if df is None or not len(df):
        return "_(empty)_\n"
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda v, label=c in labels: _fmt(v, floatfmt, label))
    return "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * len(d.columns) + "\n" + \
        "\n".join("| " + " | ".join(map(str, r)) + " |" for r in d.itertuples(index=False)) + "\n"


# --------------------------------------------------------------------------- report
def _stage_a_name(cfg):
    """Name of stage A in the report: the test of the paper, or the stage of another configuration."""
    test = PAPER_TEST_OF_STAGE_A.get(cfg.get("name"))
    return f"Test {test}" if test else f"Stage A of the experiment `{cfg.get('name')}`"


def gated_report(exp, store, gates=GATES):
    cfg, log = exp.cfg, exp.log
    out = exp.dir / "summary" / "gated"
    out.mkdir(parents=True, exist_ok=True)
    df = build_readouts(exp.dir, cfg, store, gates=gates, log=log)
    h = df.attrs["horizon"]
    df.to_csv(out / "readouts.csv", index=False)
    rep = ["# Gated evaluation report\n",
           "All readouts are kept. Gates (see `pipeline/gated.py`): G_stable (all long-term runs on the attractor and a "
           "bounded Lyapunov run), G_stats (latent and physical statistics within the CAE/sampling floors), G_dyn (LE1 and KY "
           "inside the fixed-mean physical KS band). PASS = all three. Headline configurations are chosen on validation only.\n",
           f"Gate thresholds: `{json.dumps({k: v for k, v in gates.items() if k not in ('n_boot', 'seed')})}`\n"]
    missing = int((df.has_longterm == 0).sum())
    if missing:
        rep.append(f"**Warning:** {missing} readouts have no re-run long-term statistics yet (derived/lt); their "
                   "G_stable/G_stats/PASS are 0 by construction.\n")
    if df.d_repro_dw1.notna().any():
        rep.append(f"Reproduction check of the long-term re-runs: max |dW1| = {np.nanmax(df.d_repro_dw1):.2e}.\n")
    else:           # no repeated long-term calculation (derived/lt) to compare the test stage with
        rep.append("No independent long-term comparison is available.\n")
    # window covariate
    hz = R.window_horizons(store, "test")
    A = df[df.stage == "A"]
    sel = A[A.L.isin([8, 10]) & (A.q >= 12)]
    if len(sel):
        wm = window_matrix(sel).mean(0)
        from scipy import stats
        rep.append("## Window difficulty\n" + _md(pd.DataFrame([
            {"horizon": k, "mean_lt": float(np.mean(hz[k])), "min_lt": float(np.min(hz[k])),
             "censored": float(np.mean(hz[k + "_censored"])),
             "spearman_with_window_mean_vpt (L8/L10, q>=12)": stats.spearmanr(wm, hz[k]).statistic}
            for k in ("butterfly", "discretisation")])) +
            f"VPT is normalised by the '{gates['horizon']}' horizon (`vpt_norm`).\n")
    # stage A
    if len(A):
        mm = marginals(A, gates=gates); mm.to_csv(out / "marginals_A.csv", index=False)
        ct = contrasts(A, gates=gates); ct.to_csv(out / "contrasts_A.csv", index=False)
        sc = scorecard(A); sc.to_csv(out / "scorecard_A.csv", index=False)
        rep.append(f"## Stage A: {len(A)} readouts (all kept)\n### Marginals (VPT CI: bootstrap over seeds and windows; rates: Wilson)\n"
                   + _md(mm[["factor", "level", "n", "vpt", "vpt_lo", "vpt_hi", "vpt_norm", "G_stable", "G_stats", "G_dyn", "PASS"]]))
        if complete_grid(A):
            vd = variance_decomposition(A); vd.to_csv(out / "variance_A.csv", index=False)
            rep.append("### Variance decomposition of per-window VPT (balanced design; shares sum to 1)\n" + _md(vd))
        else:       # incomplete grid: no decomposition, and the table of an earlier report is deleted
            (out / "variance_A.csv").unlink(missing_ok=True)
            rep.append(f"{_stage_a_name(cfg)} does not form a complete grid. We report the marginal means.\n")
        for a, b in (("L", "q"), ("L", "leak"), ("L", "circuit")):
            for val in ("test_vpt_latent_mean", "G_stable", "PASS"):
                t = A.pivot_table(index=a, columns=b, values=val, aggfunc="mean")
                t.to_csv(out / f"table_A_{a}_x_{b}_{val}.csv")
                rep.append(f"### {val}: {a} x {b}\n" + _md(t.reset_index()))
        hl = []
        for L, g in sc.groupby("L"):
            best = g.loc[g.val_vpt.idxmax()]
            hl.append(best)
        hl = pd.DataFrame(hl)
        hl.to_csv(out / "headline_A.csv", index=False)
        rep.append("### Headline per L (selected on validation VPT; gates reported, not used)\n" + _md(hl[[
            "L", "circuit", "q", "leak", "val_vpt", "vpt", "vpt_physical", "vpt_norm", "stable_rate", "stats_rate",
            "dyn_rate", "pass_rate", "le1_rel_err_fm", "ky_fm", "le_tail_err_fm"]]))
        rep.append("### Top 15 configurations by validation VPT\n" + _md(sc.sort_values("val_vpt", ascending=False).head(15)[[
            "L", "circuit", "q", "leak", "val_vpt", "vpt", "vpt_norm", "stable_rate", "pass_rate", "vpt_if_pass", "ky_fm"]]))
        sig = ct[(ct.ci_lo > 0) | (ct.ci_hi < 0)]
        rep.append(f"### Paired contrasts (window-paired, matched on all other factors and seed): {len(sig)} of {len(ct)} "
                   "have a 95% CI excluding 0; full table in contrasts_A.csv\n" + _md(ct[ct.factor.isin(["circuit", "leak"])]
                   [["factor", "a", "b", "n_pairs", "diff_b_minus_a", "ci_lo", "ci_hi", "frac_b_better", "d_stable"]]))
    # stage D: paired against stage A circuit 200
    D = df[df.stage == "D"]
    if len(D) and len(A):
        ref = int(cfg["stages"]["D"]["reference_circuit"])
        keys = ["L", "q", "seed", "leak"]
        Ar = A[A.circuit == ref].set_index(keys)
        rows = []
        rng = np.random.default_rng(gates["seed"])
        for c, g in D.groupby("circuit"):
            g = g.set_index(keys); idx = g.index.intersection(Ar.index)
            Dm = window_matrix(g.loc[idx].reset_index()) - window_matrix(Ar.loc[idx].reset_index())
            dw = Dm.mean(0)
            boot = np.array([dw[rng.integers(0, len(dw), len(dw))].mean() for _ in range(gates["n_boot"])])
            rows.append({"circuit": c, "vs": ref, "n_pairs": len(idx), "vpt_ref": Ar.loc[idx].test_vpt_latent_mean.mean(),
                         "vpt": g.loc[idx].test_vpt_latent_mean.mean(), "diff": dw.mean(),
                         "ci_lo": np.quantile(boot, 0.025), "ci_hi": np.quantile(boot, 0.975),
                         "frac_better": float(np.mean(Dm.mean(1) > 0)),
                         "stable_ref": Ar.loc[idx].G_stable.mean(), "stable": g.loc[idx].G_stable.mean(),
                         "pass_ref": Ar.loc[idx].PASS.mean(), "pass": g.loc[idx].PASS.mean()})
        ab = pd.DataFrame(rows); ab.to_csv(out / "ablation_D.csv", index=False)
        rep.append("## Stage D (all rows, window-paired vs circuit 200)\n" + _md(ab))
    # stage B
    Bd = df[df.stage == "B"]
    if len(Bd):
        sb = scorecard(Bd); sb.to_csv(out / "scaling_B.csv", index=False)
        rep.append("## Stage B: training length\n" + _md(sb[["L", "circuit", "q", "leak", "train_lt", "n_seeds", "vpt",
                   "vpt_norm", "stable_rate", "pass_rate", "le1_rel_err_fm", "ky_fm"]]))
    (out / "report.md").write_text("\n".join(rep))
    log(f"gated report: {len(df)} readouts -> {out}")
    return df
