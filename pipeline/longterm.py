"""Re-run the long-term closed loops of finished tasks from their saved readouts.

For every task with DONE and readouts.npz, and every saved readout (length, leak): the same n_runs
closed loops as the test stage (same washout windows, same length), then
  * per-run stability diagnostics (metrics.run_stability), so stability is a per-run outcome;
  * pooled latent statistics (v1, as the test stage; `repro_dw1` = |recomputed - stored| is a check);
  * v2 physical statistics on mean-corrected decoded fields vs the v2 reference.
Trajectories are kept (float32, every `keep_stride` steps) for later analyses.

Output per task: <exp>/derived/lt/<task_id>.npz (atomic). Existing files are skipped, so the job resumes.
    python -m pipeline longterm --config pipeline/configs/paper.yaml [--stage A] [--only REGEX]
"""
import json
import os
import re
import time
from pathlib import Path

import numpy as np

from pipeline import metrics as M
from pipeline.references import decode_physical, long_term_reference2


def longterm_metrics(runs, latent, ref2, cfg):
    """v2 long-term metrics of a list of latent closed loops (transient already discarded): per-run stability,
    pooled latent statistics and v2 physical statistics of the mean-corrected decoded fields. Used by the test
    stage (pipeline.evaluation) and by the re-run of finished tasks below."""
    n_q = int(cfg["references"]["lt_quantiles"])
    n_m = int(cfg["references"].get("spectrum_modes_v2", 8))
    Lx = float(cfg["ks"]["L"])
    ref_lat, ref_phys = ref2["ref_latent"], ref2["ref_phys"]
    per = [M.run_stability(r, ref_lat) for r in runs]
    m = {"runs": per, "all_finite": int(all(p["finite"] for p in per))}
    pool = np.concatenate(runs)
    if m["all_finite"] and np.all(np.abs(pool) < 1e6):
        m.update({k: v for k, v in M.latent_compare(M.latent_stats(pool, n_q), ref_lat).items() if np.isscalar(v)})
        U = decode_physical(latent, pool[::2])
        m.update(M.physical_compare2(M.physical_stats2(U, n_q, Lx, n_m, ref_phys["edges"]), ref_phys))
    return m


def task_dirs(exp_dir, stage=None, only=None):
    out = []
    for d in sorted((Path(exp_dir) / "tasks").iterdir()):
        if not (d / "DONE").exists() or not (d / "readouts.npz").exists():
            continue
        if stage and not d.name.startswith(stage + "_"):
            continue
        if only and not re.search(only, d.name):
            continue
        out.append(d)
    return out


def rerun_task(tdir, cfg, store, out_dir, keep_stride=4, workers=None, log=print):
    from pipeline.runner import Task, TaskRunner
    from pipeline.evaluation import Evaluator
    out = Path(out_dir) / f"{tdir.name}.npz"
    if out.exists():
        return "done"
    t0 = time.perf_counter()
    spec = json.loads((tdir / "task.json").read_text())
    task = Task(**{k: spec[k] for k in ("stage", "L", "circuit", "q", "seed", "leaks", "lambdas", "train_lt")},
                tag=spec.get("tag", ""), meta=spec.get("meta", {}))
    ro = np.load(tdir / "readouts.npz")
    W, alpha = ro["W"], ro["alpha"]                     # W: (n_len, n_leak, N, d)
    leaks = [float(l) for l in ro["leaks"]]
    latent = store.latent(task.L)
    ref2 = long_term_reference2(latent)
    qesn = TaskRunner.make_qesn(type("R", (), {"cfg": cfg})(), task)
    ev = Evaluator(qesn, alpha, latent, cfg, workers=workers, log=lambda *a: None)
    lt = cfg["evaluation"]["long_term"]
    nl = latent.n_lyap
    lt_steps, lt_discard = int(lt["length_lt"] * nl), int(lt["discard_lt"] * nl)
    wpt = store.d["test"]["windows_per_traj"]
    lt_windows = [i * wpt for i in range(lt["n_runs"])]
    wdata = [wd for wd in latent.window_data("test") if wd[0]["id"] in lt_windows]
    x_end, _ = ev.washouts(wdata, leaks)
    readouts = [(i, k) for i in range(W.shape[0]) for k in range(W.shape[1])]
    W_d = {key: ev._put(W[key]) for key in readouts}
    eps_d = {l: ev._put(l) for l in leaks}
    x0_d = {kk: ev._put(v) for kk, v in x_end.items()}
    jobs, index = [], []
    for (i, k) in readouts:
        for wid in lt_windows:
            jobs.append(lambda i=i, k=k, wid=wid: np.asarray(
                ev.kern["closed_loop"](x0_d[wid, leaks[k]], W_d[i, k], ev.alpha_seq, eps_d[leaks[k]],
                                       n_steps=lt_steps - 1)[2]))
            index.append((i, k, wid))
    res = ev._pool(jobs)
    runs = {}
    for (i, k, wid), Y in zip(index, res):
        runs.setdefault((i, k), []).append(Y)
    ref_lat = ref2["ref_latent"]
    metrics, trajs = [], []
    for (i, k) in readouts:
        rs = [r[lt_discard:] for r in runs[i, k]]
        m = longterm_metrics(rs, latent, ref2, cfg)
        m.update({"length_index": i, "leak": leaks[k], "n_rows": int(ro["n_rows"][i])})
        metrics.append(m)
        trajs.append(np.stack([r[::keep_stride] for r in rs]).astype(np.float32))
    # reproduction check against the stored test-stage pooled latent W1 (same loops, same windows)
    import pickle
    with open(tdir / "test.pkl", "rb") as f:
        te = pickle.load(f)["results"]
    for m in metrics:
        key = (m["length_index"], leaks.index(m["leak"]))
        stored = te.get(key, {}).get("long_term", {}).get("lt_w1_latent", np.nan)
        m["repro_dw1"] = float(abs(m.get("lt_w1_latent", np.nan) - stored)) if np.isfinite(stored) else np.nan
    tmp = Path(str(out) + f".tmp{os.getpid()}.npz")
    np.savez(tmp, metrics=np.array(json.dumps(metrics, default=float)), traj=np.stack(trajs),
             keep_stride=np.int64(keep_stride), time=np.float64(time.perf_counter() - t0))
    os.replace(tmp, out)
    log(f"{tdir.name}: {len(readouts)} readouts, {time.perf_counter() - t0:.0f}s, max repro_dw1 "
        f"{np.nanmax([m['repro_dw1'] for m in metrics]):.2e}")
    return "ran"


def run_all(exp, store, stage=None, only=None, workers=None):
    from QRC.qrc_SGD_new import clear_kernel_cache
    out_dir = exp.dir / "derived" / "lt"
    out_dir.mkdir(parents=True, exist_ok=True)
    dirs = task_dirs(exp.dir, stage, only)
    # q ascending so cheap tasks finish first; within q, L then circuit
    dirs.sort(key=lambda d: (int(re.search(r"_q(\d+)", d.name).group(1)), d.name))
    exp.log(f"longterm: {len(dirs)} tasks, {sum((out_dir / f'{d.name}.npz').exists() for d in dirs)} already done")
    n_failed = 0
    for d in dirs:
        try:
            rerun_task(d, exp.cfg, store, out_dir, workers=workers, log=exp.log)
        except Exception:
            import traceback
            n_failed += 1
            exp.log(f"{d.name}: longterm FAILED\n{traceback.format_exc()}")
        finally:
            clear_kernel_cache()        # compiled kernels accumulate (see runner.TaskRunner.run)
    exp.log(f"longterm: finished ({n_failed} failed)" if n_failed else "longterm: finished")
    return n_failed                     # the command line exits with a non-zero status if any re-run failed
