"""Command line: python -m pipeline <command> --config pipeline/configs/paper.yaml [options]

  prepare     simulate the KS splits, encode them with every CAE, compute the reference spectra and
              long-term statistics (cached; run once, ~1 h for the paper config)
  run         run the tasks of a stage (A: grid, B: training-length scaling, D: metrology ablation)
  circuits    stage C: feature-map metrics on KS-encoded inputs
  status      progress of a stage
  collect     write summary/stage_*.csv from the finished tasks
  gated       gated report (summary/gated/): stability, statistics and dynamics gates per readout
  longterm    re-run the long-term closed loops of finished tasks from their stored readouts (derived/lt/)
  estimate    measure the per-step costs on this machine and predict the runtime of the config
  list        print the tasks of a stage
"""
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")   # before jax is imported

import argparse
import sys
import time

from pipeline.config import REPO_ROOT, load_config

for _p in (REPO_ROOT / "QESN", REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _tasks(cfg, exp, stage):
    from pipeline.runner import grid_tasks, stage_b_tasks
    if stage in ("A", "D"):
        return grid_tasks(cfg, stage)
    if stage == "B":
        return stage_b_tasks(cfg, exp.dir)
    raise ValueError(stage)


def _filter(tasks, expr):
    """--only 'q<=10 and L==8' evaluated on the task fields (stage, L, circuit, q, seed)."""
    if not expr:
        return tasks
    return [t for t in tasks if eval(expr, {}, {"stage": t.stage, "L": t.L, "circuit": t.circuit, "q": t.q,
                                                 "seed": t.seed})]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m pipeline", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["prepare", "run", "circuits", "status", "collect", "estimate", "list", "longterm", "gated"])
    ap.add_argument("--config", default=str(REPO_ROOT / "pipeline/configs/paper.yaml"))
    ap.add_argument("--stage", default="A", choices=["A", "B", "D", "all"])
    ap.add_argument("--only", default=None, help="python filter on task fields, e.g. \"q<=11 and L in (8, 10)\"")
    ap.add_argument("--shard", default=None, help="i/n: run every n-th task starting at i (e.g. SLURM arrays)")
    ap.add_argument("--max-tasks", type=int, default=None, help="stop after this many tasks were run")
    ap.add_argument("--max-hours", type=float, default=None, help="do not start a new task after this many hours")
    ap.add_argument("--workers", type=int, default=None, help="evaluation threads (default 2/3 of the cores)")
    ap.add_argument("--stale-hours", type=float, default=24.0)
    ap.add_argument("--no-gated", action="store_true", help="run: skip the gated report at the end")
    ap.add_argument("--force", action="store_true", help="accept a config that differs from the frozen one")
    ap.add_argument("--set", action="append", default=[], help="override, e.g. --set model.device=cpu")
    ap.add_argument("--measure-qubits", default=None, help="estimate: comma list of qubits to measure")
    ap.add_argument("--remeasure", action="store_true", help="estimate: ignore cached measurements")
    a = ap.parse_args(argv)

    overrides = {}
    for s in a.set:
        key, val = s.split("=", 1)
        import yaml
        d = overrides
        parts = key.split(".")
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = yaml.safe_load(val)
    cfg = load_config(a.config, overrides)

    if a.command == "estimate":
        from pipeline.estimate import estimate
        estimate(cfg, measure_qubits=None if a.measure_qubits is None else [int(q) for q in a.measure_qubits.split(",")],
                 remeasure=a.remeasure)
        return

    from pipeline.runner import Experiment, TaskRunner, collect, status
    from pipeline.data import DataStore
    exp = Experiment(cfg, force=a.force, log_file=a.command in ("prepare", "run", "circuits", "longterm", "gated"))
    store = DataStore(cfg, log=exp.log)

    if a.command == "prepare":
        t0 = time.perf_counter()
        meta = store.ensure_physical()
        exp.log(f"data in {store.root} (maxnorm {meta['maxnorm']:.4f}, sigma_u {meta['sigma_u']:.4f})")
        store.ks_lyapunov_reference()
        store.physical_reference()
        dims = sorted(set(cfg["stages"]["A"]["latent_dims"]) | set(cfg["stages"]["B"]["latent_dims"])
                      | set(cfg["stages"]["C"]["latent_dims"]))
        for L in dims:
            lat = store.latent(L)
            lat.prepare()
            fl = lat.long_term_reference()["floors"]
            exp.log(f"L={L}: sigma_latent {lat.sigma_latent:.4f}, CAE reconstruction NRMSE {fl['cae_recon_nrmse']:.4f}, "
                    f"W1 latent floor {fl['lt_w1_latent_floor']:.4f}")
        from pipeline import references as R2
        R2.physical_reference2(store)
        R2.ks_lyapunov_reference_fixed_mean(store, log=exp.log)
        R2.window_horizons(store, "test")
        for L in dims:
            R2.long_term_reference2(store.latent(L))
        exp.log("v2 references (physical, fixed-mean KS LEs, window horizons, CAE floors) ready")
        exp.log(f"prepare done in {time.perf_counter() - t0:.0f}s")
        return

    if a.command == "circuits":
        from pipeline.circuits import run_stage_c
        run_stage_c(exp, store, log=exp.log)
        return

    if a.command == "collect":
        for stage, n in collect(exp.dir):
            print(f"stage {stage}: {n} rows -> {exp.dir / 'summary'}")
        return

    if a.command == "longterm":
        from pipeline.longterm import run_all
        n_failed = run_all(exp, store, stage=None if a.stage == "all" else a.stage, only=a.only, workers=a.workers)
        if n_failed:
            exp.log(f"{n_failed} long-term re-run(s) failed (traceback above); a new run retries them")
            sys.exit(1)
        return

    if a.command == "gated":
        from pipeline.gated import gated_report
        collect(exp.dir)
        gated_report(exp, store)
        return

    tasks = _filter(_tasks(cfg, exp, a.stage), a.only)
    if a.shard:
        i, n = (int(x) for x in a.shard.split("/"))
        tasks = tasks[i::n]

    if a.command == "list":
        for t in tasks:
            print(t.id, t.leaks, t.train_lt)
        print(f"{len(tasks)} tasks")
        return
    if a.command == "status":
        print(status(exp.dir, tasks))
        return

    # run
    runner = TaskRunner(exp, store, workers=a.workers)
    exp.log(f"stage {a.stage}: {len(tasks)} tasks ({status(exp.dir, tasks)}) in {exp.dir}")
    t_start, n_ran, n_failed = time.time(), 0, 0
    for t in tasks:
        if a.max_tasks is not None and n_ran >= a.max_tasks:
            break
        if a.max_hours is not None and (time.time() - t_start) / 3600 > a.max_hours:
            exp.log("max-hours reached")
            break
        r = runner.run(t, a.stale_hours)
        n_failed += r == "failed"
        if r in ("ran", "failed"):
            n_ran += 1
            if n_ran % 10 == 0:
                collect(exp.dir)
    collect(exp.dir)
    exp.log(f"stage {a.stage}: {status(exp.dir, tasks)}")
    gated_failed = False
    if not a.no_gated:
        try:
            from pipeline.gated import gated_report
            gated_report(exp, store)
        except Exception:
            import traceback
            gated_failed = True
            exp.log(f"gated report failed (run `python -m pipeline gated` to retry):\n{traceback.format_exc()}")
    if n_failed:
        exp.log(f"{n_failed} task(s) failed (traceback in tasks/<id>/ERROR); a new run retries them")
    if n_failed or gated_failed:
        sys.exit(1)                     # a failed task or a failed gated report is a failed run


if __name__ == "__main__":
    main()
