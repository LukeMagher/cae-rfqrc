"""Task runner: enumeration, claiming, per-stage checkpoints and result rows.

One task = one reservoir realisation: (stage, latent dim L, circuit, qubits, seed). It runs
    train     one streamed pass over the training trajectories for every leak rate, lambda and
              nested training length  -> train.npz
    validate  closed-loop VPT on the validation windows for every readout, lambda selection per
              (length, leak)          -> val.npz
    test      the selected readouts on the test windows, long-term runs, Lyapunov run -> test.pkl
    finalize  result.json (one row per (length, leak)) and DONE
Each stage writes its file atomically, so an interrupted task resumes at the first missing stage
and a finished task is never recomputed. Tasks are claimed with a lock file (pid, host, time), so
several workers can share one experiment directory; stale locks (dead pid on this host, or older
than --stale-hours) are taken over.

Task order (stage A): seed-major, then qubits, latent dim, circuit. If a run stops early, the
completed tasks form full factorial replicates (all seeds 0..k done), cheapest qubits first.
"""
import json
import math
import os
import pickle
import platform
import socket
import subprocess
import time
import traceback
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np

from pipeline.config import experiment_hash, lyap_steps, resolve_data, REPO_ROOT
from pipeline import metrics as M


@dataclass
class Task:
    stage: str
    L: int
    circuit: int
    q: int
    seed: int
    leaks: list
    lambdas: list
    train_lt: list
    tag: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def id(self):
        return f"{self.stage}_L{self.L}_c{self.circuit}_q{self.q}_s{self.seed}{self.tag}"


def alpha_seed(cfg, circuit, q, seed):
    """Reservoir realisation seed: depends on (circuit family, qubits, replicate) only, so the same
    reservoir is used for every latent dim, leak rate and lambda (paired comparisons). The
    metrology variants 200/201/202 form one family: same seed, hence identical block weights (the
    stage-D ablation changes only the state preparation)."""
    from QRC.unitary import METROLOGY_CONFIGS
    from QRC import archs
    family = METROLOGY_CONFIGS[0] if int(circuit) in METROLOGY_CONFIGS else int(circuit)
    if archs.is_arch(circuit):
        family = archs.family(circuit)
    return int(np.random.SeedSequence([int(cfg["model"]["alpha_master_seed"]), family, int(q),
                                       int(seed)]).generate_state(1)[0])


def grid_tasks(cfg, stage):
    """Full-factorial stage (A: main grid, D: metrology ablation). Seed-major order."""
    G = cfg["stages"][stage]
    return [Task(stage, L, c, q, s, G["leak_rates"], G["lambdas"], G["train_lt"])
            for s in G["seeds"] for q in G["qubits"] for L in G["latent_dims"] for c in G["circuits"]]


def stage_a_tasks(cfg):
    return grid_tasks(cfg, "A")


def stage_b_tasks(cfg, exp_dir):
    """Top-k (circuit, q, leak) per latent dim by mean validation VPT (selected lambda) over the
    stage-A seeds. Only validation data are used for the selection."""
    B = cfg["stages"]["B"]
    rows = collect_rows(exp_dir, B["select_from"])
    if not rows:
        raise RuntimeError(f"stage B needs stage {B['select_from']} results")
    import pandas as pd
    df = pd.DataFrame(rows)
    A = cfg["stages"][B["select_from"]]
    tasks = []
    for L in B["latent_dims"]:
        d = df[df.L == L]
        n_expected = len(A["circuits"]) * len(A["qubits"]) * len(A["seeds"]) * len(A["leak_rates"])
        if len(d) < n_expected:
            raise RuntimeError(f"stage B: stage {B['select_from']} incomplete for L={L} "
                               f"({len(d)}/{n_expected} rows); finish it first")
        g = d.groupby(["circuit", "q", "leak"])["val_vpt_mean"].mean().sort_values(ascending=False)
        top = g.head(B["top_k"])
        by_cq = {}
        for (c, q, leak), v in top.items():
            by_cq.setdefault((int(c), int(q)), []).append(float(leak))
        for (c, q), leaks in by_cq.items():
            for s in B["seeds"]:
                tasks.append(Task("B", L, c, q, s, sorted(leaks), B["lambdas"], B["train_lt"],
                                  meta={"selected_by": "val_vpt_mean", "val_score": {str(l): float(g[(c, q, l)]) for l in leaks}}))
    return tasks


# --------------------------------------------------------------------------- experiment directory
class Experiment:
    def __init__(self, cfg, force=False, log_file=True):
        self.cfg = cfg
        self.dir = resolve_data(cfg["output_dir"])
        self.tasks_dir = self.dir / "tasks"
        self.tasks_dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "logs").mkdir(exist_ok=True)
        self.hash = experiment_hash(cfg)
        frozen = self.dir / "config.json"
        if frozen.exists():
            old = json.loads(frozen.read_text())
            if old["hash"] != self.hash and not force:
                raise RuntimeError(f"{frozen} was created with a different configuration (hash {old['hash']} "
                                   f"!= {self.hash}). Use a new output_dir, or --force to continue anyway.")
        else:
            frozen.write_text(json.dumps({"hash": self.hash, "config": cfg, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                                          "environment": environment()}, indent=1, default=str))
        self.log_path = self.dir / "logs" / f"run_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}.log" if log_file else None

    def log(self, msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        if self.log_path is not None:
            with open(self.log_path, "a") as f:
                f.write(line + "\n")


def environment():
    def ver(m):
        try:
            return __import__(m).__version__
        except Exception:
            return None
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT,
                                    capture_output=True, text=True).stdout.strip())
    except Exception:
        commit, dirty = None, None
    return {"git_commit": commit, "git_dirty": dirty, "host": socket.gethostname(), "python": platform.python_version(),
            **{m: ver(m) for m in ("numpy", "scipy", "jax", "qiskit", "torch")}}


# --------------------------------------------------------------------------- locking
def _pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def claim(tdir, stale_hours=24.0):
    """Atomically claim a task directory. Returns True if this process owns it."""
    tdir.mkdir(parents=True, exist_ok=True)
    lock = tdir / "LOCK"
    me = {"pid": os.getpid(), "host": socket.gethostname(), "time": time.time()}
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w") as f:
                json.dump(me, f)
            return True
        except FileExistsError:
            try:
                info = json.loads(lock.read_text())
            except Exception:
                info = {"pid": -1, "host": "", "time": 0}
            stale = (time.time() - info.get("time", 0)) > stale_hours * 3600
            dead = info.get("host") == me["host"] and not _pid_alive(int(info.get("pid", -1)))
            if info.get("pid") == me["pid"] and info.get("host") == me["host"]:
                return True
            if stale or dead:
                lock.unlink(missing_ok=True)
                continue
            return False
    return False


def touch_lock(tdir):
    lock = tdir / "LOCK"
    try:
        info = json.loads(lock.read_text())
        info["time"] = time.time()
        lock.write_text(json.dumps(info))
    except Exception:
        pass


def release(tdir):
    (tdir / "LOCK").unlink(missing_ok=True)


def _save_pickle(path, obj):
    tmp = Path(str(path) + f".tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def _load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


# --------------------------------------------------------------------------- one task
class TaskRunner:
    def __init__(self, exp, store, workers=None):
        self.exp, self.cfg, self.store = exp, exp.cfg, store
        self.workers = workers
        self.n_lyap = lyap_steps(self.cfg)

    def make_qesn(self, task):
        from QRC.qrc_SGD_new import QuantumReservoirNetwork
        from QRC import archs
        m = self.cfg["model"]
        n_feat = archs.n_features(task.circuit, task.q, task.L) if archs.is_arch(task.circuit) else 2 ** task.q
        return QuantumReservoirNetwork(1.0, task.leaks[0], 1, task.lambdas[0], 0, 1, task.q, n_feat, task.L,
                                       task.circuit, device=m["device"], seq_device=m["seq_device"],
                                       chunk_size=m["chunk_size"], backend=m["backend"])

    def run(self, task, stale_hours=24.0):
        tdir = self.exp.tasks_dir / task.id
        spec = tdir / "task.json"
        if spec.exists():
            old = json.loads(spec.read_text())
            for k in ("leaks", "lambdas", "train_lt"):
                if [float(x) for x in old[k]] != [float(x) for x in getattr(task, k)]:
                    raise RuntimeError(f"{task.id}: {k} changed since the task was started ({old[k]} -> "
                                       f"{getattr(task, k)}); use a new output_dir or delete {tdir}")
        if (tdir / "DONE").exists():
            return "done"
        if not claim(tdir, stale_hours):
            return "locked"
        try:
            t0 = time.perf_counter()
            self._run(task, tdir)
            self.exp.log(f"{task.id}: finished in {time.perf_counter() - t0:.0f}s")
            return "ran"
        except Exception:
            (tdir / "ERROR").write_text(traceback.format_exc())
            self.exp.log(f"{task.id}: FAILED\n{traceback.format_exc()}")
            return "failed"
        finally:
            release(tdir)
            # Compiled XLA kernels accumulate across (circuit, q) and eventually exhaust the process's
            # memory mappings ("LLVM ERROR: Unable to allocate section memory!" -> SIGABRT).
            from QRC.qrc_SGD_new import clear_kernel_cache
            clear_kernel_cache()

    def _run(self, task, tdir):
        from pipeline.evaluation import Evaluator
        cfg, log = self.cfg, self.exp.log
        (tdir / "task.json").write_text(json.dumps(asdict(task), indent=1, default=str))
        (tdir / "ERROR").unlink(missing_ok=True)
        latent = self.store.latent(task.L)
        latent.prepare()
        qesn = self.make_qesn(task)
        aseed = alpha_seed(cfg, task.circuit, task.q, task.seed)
        alpha = qesn.generate_alpha(aseed, cfg["model"]["alpha_range"])
        timings = {}
        log(f"{task.id}: start (alpha seed {aseed}, device {qesn.device}, seq {qesn.seq_device})")

        # ---- train
        p_train = tdir / "train.npz"
        if p_train.exists():
            tr = dict(np.load(p_train, allow_pickle=True))
        else:
            t0 = time.perf_counter()
            rows_per_traj = self.store.train_rows_per_traj()
            n_rows = [int(t * self.n_lyap) for t in task.train_lt]
            segments = latent.train_segments(math.ceil(max(n_rows) / rows_per_traj))
            res = qesn.train_segments(segments, alpha, leak_rates=task.leaks, betas=task.lambdas, n_rows=n_rows,
                                      beta_mode=cfg["model"]["beta_mode"], verbose=False)
            gs = res.gram_stats
            tr = {"W": res.W, "beta_abs": res.beta_abs, "n_rows": np.array(res.n_rows), "leaks": res.leak_rates,
                  "lambdas": res.betas,
                  "pr_centred": np.array([[s["pr_centred"] for s in g] for g in gs]),
                  "pr_uncentred": np.array([[s["pr_uncentred"] for s in g] for g in gs]),
                  "mean_eig": np.array([[s["mean_eig"] for s in g] for g in gs]),
                  "solver_branch": res.solver_branch,
                  "timings": np.array(json.dumps({**res.timings, "total": time.perf_counter() - t0}))}
            np.savez(str(p_train) + ".tmp.npz", **tr)
            os.replace(str(p_train) + ".tmp.npz", p_train)
            log(f"{task.id}: trained {len(n_rows)} lengths x {len(task.leaks)} leaks x {len(task.lambdas)} lambdas "
                f"on {sum(len(s[1]) for s in segments)} rows in {time.perf_counter() - t0:.0f}s "
                f"({json.loads(str(tr['timings']))})")
            touch_lock(tdir)
        timings["train"] = json.loads(str(tr["timings"]))
        W, n_rows, leaks, lambdas = tr["W"], [int(r) for r in tr["n_rows"]], [float(l) for l in tr["leaks"]], \
            [float(b) for b in tr["lambdas"]]

        ev = Evaluator(qesn, alpha, latent, cfg, workers=self.workers, log=log)

        # ---- validate (all readouts) and select lambda per (length, leak)
        p_val = tdir / "val.npz"
        if p_val.exists():
            va = dict(np.load(p_val))
        else:
            t0 = time.perf_counter()
            readouts = [{"key": (i, k, b), "W": W[i, k, b], "leak": leaks[k]}
                        for i in range(len(n_rows)) for k in range(len(leaks)) for b in range(len(lambdas))]
            out = ev.validate(readouts)
            shape = (len(n_rows), len(leaks), len(lambdas))
            n_win = len(next(iter(out.values()))["vpt"])
            vpt = np.zeros(shape + (n_win,))
            cens = np.zeros(shape + (n_win,), bool)
            onestep = np.full(shape, np.nan)
            for (i, k, b), o in out.items():
                vpt[i, k, b], cens[i, k, b] = o["vpt"], o["censored"]
                onestep[i, k, b] = o.get("onestep", np.nan)
            sel = select_lambda(vpt)
            va = {"vpt": vpt, "censored": cens, "onestep": onestep, "selected": sel,
                  "time": np.float64(time.perf_counter() - t0)}
            np.savez(str(p_val) + ".tmp.npz", **va)
            os.replace(str(p_val) + ".tmp.npz", p_val)
            touch_lock(tdir)
        scr = cfg["evaluation"].get("stability_screen") or {}
        if scr.get("enabled") and "screen_pass" not in va:
            t0 = time.perf_counter()
            va = self._screen(ev, W, leaks, lambdas, n_rows, va, scr)
            np.savez(str(p_val) + ".tmp.npz", **va)
            os.replace(str(p_val) + ".tmp.npz", p_val)
            timings["screen"] = time.perf_counter() - t0
            touch_lock(tdir)
        timings["validate"] = float(va["time"])
        sel = va["selected"]

        # ---- test the selected readouts
        p_test = tdir / "test.pkl"
        if p_test.exists():
            te = _load_pickle(p_test)
        else:
            t0 = time.perf_counter()
            readouts = [{"key": (i, k), "W": W[i, k, sel[i, k]], "leak": leaks[k]}
                        for i in range(len(n_rows)) for k in range(len(leaks))]
            te = {"results": ev.test(readouts, latent.long_term_reference(), latent.latent_lyapunov_reference()),
                  "time": time.perf_counter() - t0}
            _save_pickle(p_test, te)
            touch_lock(tdir)
        timings["test"] = te["time"]

        # ---- finalize
        rows = self._rows(task, aseed, tr, va, te, latent, qesn)
        result = {"task": asdict(task), "id": task.id, "alpha_seed": aseed, "rows": rows,
                  "val_table": self._val_table(task, tr, va), "timings": timings,
                  "device": str(qesn.device), "seq_device": str(qesn.seq_device),
                  "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "experiment_hash": self.exp.hash,
                  "environment": environment()}
        tmp = tdir / f"result.json.tmp{os.getpid()}"
        tmp.write_text(json.dumps(result, indent=1, default=_json_default))
        os.replace(tmp, tdir / "result.json")
        if cfg["evaluation"]["save_readouts"]:
            Wsel = np.stack([np.stack([W[i, k, sel[i, k]] for k in range(len(leaks))]) for i in range(len(n_rows))])
            np.savez_compressed(tdir / "readouts.npz", W=Wsel, alpha=alpha, n_rows=np.array(n_rows), leaks=np.array(leaks),
                                lambdas=np.array([[lambdas[sel[i, k]] for k in range(len(leaks))] for i in range(len(n_rows))]))
        (tdir / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
        if not cfg["evaluation"]["keep_all_readouts"]:
            # (after DONE: a resumed task always finds W) keep the small arrays of train.npz, drop the
            # (lengths x leaks x lambdas) readouts
            small = {k: v for k, v in tr.items() if k != "W"}
            np.savez(str(p_train) + ".tmp.npz", **small)
            os.replace(str(p_train) + ".tmp.npz", p_train)

    def _screen(self, ev, W, leaks, lambdas, n_rows, va, scr):
        """Validation stability screen: per (length, leak), try the top_k lambdas in validation order
        (mean VPT, ties to the larger lambda, as select_lambda) and select the first whose screening closed
        loops all stay on the attractor. If none passes, the unscreened choice is kept and flagged."""
        vm = va["vpt"].mean(-1)                                       # (len, leak, lambda)
        nb = len(lambdas)
        cands = {}
        for i in range(len(n_rows)):
            for k in range(len(leaks)):
                order = sorted(range(nb), key=lambda b: (-round(float(vm[i, k, b]), 9), -lambdas[b]))
                cands[i, k] = order[:int(scr["top_k"])]
        readouts = [{"key": (i, k, b), "W": W[i, k, b], "leak": leaks[k]} for (i, k), bs in cands.items() for b in bs]
        res = ev.screen(readouts, scr)
        passed = np.full(vm.shape, -1, dtype=np.int8)
        sel, failed = va["selected"].copy(), np.zeros(va["selected"].shape, dtype=np.int8)
        for (i, k), bs in cands.items():
            for b in bs:
                passed[i, k, b] = int(res[i, k, b]["pass"])
            ok = [b for b in bs if passed[i, k, b] == 1]
            if ok:
                sel[i, k] = ok[0]
            else:
                failed[i, k] = 1
        return {**va, "selected_unscreened": va["selected"], "selected": sel, "screen_pass": passed,
                "screen_failed": failed}

    def _val_table(self, task, tr, va):
        out = []
        for i, nr in enumerate(tr["n_rows"]):
            for k, leak in enumerate(tr["leaks"]):
                for b, lam in enumerate(tr["lambdas"]):
                    v = va["vpt"][i, k, b]
                    out.append({"train_lt": float(nr) / self.n_lyap, "leak": float(leak), "lambda": float(lam),
                                "beta_abs": float(tr["beta_abs"][i, k, b]), "val_vpt_mean": float(v.mean()),
                                "val_vpt_median": float(np.median(v)), "val_vpt_sd": float(v.std(ddof=1)) if v.size > 1 else 0.0,
                                "val_onestep": float(va["onestep"][i, k, b]),
                                "selected": int(va["selected"][i, k] == b)})
        return out

    def _rows(self, task, aseed, tr, va, te, latent, qesn):
        rows = []
        for i, nr in enumerate(tr["n_rows"]):
            for k, leak in enumerate(tr["leaks"]):
                b = int(va["selected"][i, k])
                v = va["vpt"][i, k, b]
                t = te["results"][(i, k)]
                row = {"stage": task.stage, "task_id": task.id, "L": task.L, "circuit": task.circuit, "q": task.q,
                       "seed": task.seed, "alpha_seed": aseed, "layers": qesn.layers, "leak": float(leak),
                       "train_lt": float(nr) / self.n_lyap, "n_train_rows": int(nr),
                       "lambda": float(tr["lambdas"][b]), "beta_abs": float(tr["beta_abs"][i, k, b]),
                       "lambda_at_edge": int(b in (0, len(tr["lambdas"]) - 1)),
                       "val_vpt_mean": float(v.mean()), "val_vpt_median": float(np.median(v)),
                       "val_vpt_sd": float(v.std(ddof=1)) if v.size > 1 else 0.0,
                       "val_censored_frac": float(va["censored"][i, k, b].mean()),
                       "val_onestep": float(va["onestep"][i, k, b]),
                       "pr_centred": float(tr["pr_centred"][i, k]), "pr_uncentred": float(tr["pr_uncentred"][i, k]),
                       "pr_centred_frac": float(tr["pr_centred"][i, k]) / qesn.N_units,
                       "screen_failed": int(va["screen_failed"][i, k]) if "screen_failed" in va else -1,
                       "screen_changed": int(va["selected_unscreened"][i, k] != b) if "selected_unscreened" in va else -1}
                for name in ("latent", "decoded", "physical"):
                    x = t[f"vpt_{name}"]
                    lo, hi = M.bootstrap_ci(x, seed=0)
                    row.update({f"test_vpt_{name}_mean": float(x.mean()), f"test_vpt_{name}_median": float(np.median(x)),
                                f"test_vpt_{name}_iqr": float(np.quantile(x, .75) - np.quantile(x, .25)),
                                f"test_vpt_{name}_ci_lo": lo, f"test_vpt_{name}_ci_hi": hi,
                                f"test_vpt_{name}_censored_frac": float(t[f"cens_{name}"].mean())})
                row.update(t["long_term"])
                le = t["les"]
                row.update({k2: v2 for k2, v2 in le.items() if np.isscalar(v2)})
                for j in range(1, min(4, len(le["le_in_band"]))):      # LE1 is already in the scalars
                    row[f"le{j + 1}_qesn"] = le["le_qesn"][j]
                    row[f"le{j + 1}_ref"] = le["le_ref"][j]
                    row[f"le{j + 1}_in_band"] = le["le_in_band"][j]
                row["le_qesn_all"] = np.round(le["le_qesn"], 6).tolist()
                row["test_vpt_latent_all"] = t["vpt_latent"].round(4).tolist()
                rows.append(row)
        return rows


def select_lambda(vpt, tol=1e-9):
    """Index of the lambda with the highest mean validation VPT per (length, leak); ties -> the
    larger lambda (stronger regularisation). vpt: (n_len, n_leak, n_lambda, n_windows)."""
    score = vpt.mean(-1)
    best = score.max(-1, keepdims=True)
    ok = score >= best - tol
    n_lam = vpt.shape[2]
    return (n_lam - 1 - np.argmax(ok[..., ::-1], axis=-1)).astype(int)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


# --------------------------------------------------------------------------- collection
def collect_rows(exp_dir, stage=None, table="rows"):
    out = []
    for p in sorted(Path(exp_dir, "tasks").glob("*/result.json")):
        r = json.loads(p.read_text())
        if stage is not None and r["task"]["stage"] != stage:
            continue
        if table == "rows":
            out.extend(r["rows"])
        else:
            for v in r["val_table"]:
                out.append({"task_id": r["id"], "stage": r["task"]["stage"], "L": r["task"]["L"],
                            "circuit": r["task"]["circuit"], "q": r["task"]["q"], "seed": r["task"]["seed"], **v})
    return out


def collect(exp_dir):
    """Write summary/stage_<X>.csv (selected readouts) and summary/stage_<X>_val.csv (every lambda)."""
    import pandas as pd
    out_dir = Path(exp_dir) / "summary"
    out_dir.mkdir(exist_ok=True)
    written = []
    for stage in ("A", "B", "D"):
        rows = collect_rows(exp_dir, stage)
        if rows:
            df = pd.DataFrame(rows)
            df.to_csv(out_dir / f"stage_{stage}.csv", index=False)
            pd.DataFrame(collect_rows(exp_dir, stage, "val")).to_csv(out_dir / f"stage_{stage}_val.csv", index=False)
            written.append((stage, len(df)))
    return written


def status(exp_dir, tasks):
    done = [t for t in tasks if (Path(exp_dir) / "tasks" / t.id / "DONE").exists()]
    failed = [t for t in tasks if (Path(exp_dir) / "tasks" / t.id / "ERROR").exists()]
    running = [t for t in tasks if (Path(exp_dir) / "tasks" / t.id / "LOCK").exists()]
    partial = [t for t in tasks if not (Path(exp_dir) / "tasks" / t.id / "DONE").exists()
               and any((Path(exp_dir) / "tasks" / t.id / f).exists() for f in ("train.npz", "val.npz", "test.pkl"))]
    return {"total": len(tasks), "done": len(done), "failed": len(failed), "running": len(running),
            "partial": len(partial)}
