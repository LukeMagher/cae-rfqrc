"""Runtime estimate of a configuration from costs measured on this machine.

For each qubit count it measures (warm, compilation reported separately):
  * training: seconds per training row for K leak rates (states + Gram), and one ridge solve;
  * closed loop: seconds per step per trajectory when `workers` trajectories run concurrently
    (the evaluation thread pool), and the same for the Lyapunov kernel;
then multiplies by the work of every task of stages A and B (C is negligible).

Assumptions (printed): mean validation forecast length ~ assumed_val_vpt_lt + chunk/2 (early
stopping; the readouts with bad lambdas stop sooner), test forecasts ~ assumed_test_vpt_lt +
stop margin + chunk/2. Unmeasured qubit counts are extrapolated from the nearest measured one with
x2.2 per qubit (statevector cost).
"""
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from pipeline.config import lyap_steps


def _measure(q, K, dim, workers, circuit=140, rows=None, log=print):
    import jax
    from QRC.qrc_SGD_new import QuantumReservoirNetwork, solve_normal_equations, clear_kernel_cache
    N = 2 ** q
    rows = rows or int(min(16384, max(2048, 2 ** 24 // N)))
    rng = np.random.default_rng(0)
    t = np.arange(rows + 600)[:, None]
    U = 0.5 + 0.4 * np.sin(rng.uniform(0.01, 0.1, dim) * t + rng.uniform(0, 6, dim))
    qesn = QuantumReservoirNetwork(1.0, 0.3, 1, 1e-8, 0, 1, q, N, dim, circuit)
    alpha = qesn.generate_alpha(1)
    leaks = np.linspace(0.1, 1.0, K)
    seg = [(U[:500], U[500:500 + rows], U[501:501 + rows])]
    t0 = time.perf_counter()
    qesn.train_segments([(U[:100], U[100:612], U[101:613])], alpha, leak_rates=leaks, betas=[1e-8], verbose=False)
    t_compile = time.perf_counter() - t0
    t0 = time.perf_counter()
    res = qesn.train_segments(seg, alpha, leak_rates=leaks, betas=[1e-8], verbose=False)
    per_row = res.timings["states_and_gram"] / rows
    G = np.eye(N) + 1e-3
    t0 = time.perf_counter()
    solve_normal_equations(G, np.ones((N, dim)), 1e-8)
    t_solve = time.perf_counter() - t0

    W = res.W[0, 0, 0]
    seq = qesn.seq_device
    k = qesn.kernels
    Wd = jax.device_put(W, seq)
    ad = qesn._check_alpha(alpha, seq)
    ed = jax.device_put(np.float64(0.3), seq)
    x0 = jax.device_put(res.x_final[0], seq)
    n_cl = 82
    k["closed_loop"](x0, Wd, ad, ed, n_steps=n_cl)[2].block_until_ready()

    def cl_job():
        x = x0
        for _ in range(4):
            x, _, Y = k["closed_loop"](x, Wd, ad, ed, n_steps=n_cl)
        return np.asarray(Y)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda _: cl_job(), range(workers)))
    cl_step = (time.perf_counter() - t0) / (workers * 4 * n_cl)

    from QRC.qrc_SGD_new import _lyapunov_Q0
    m = 8
    Q0 = _lyapunov_Q0(N, min(m, N), 0, seq)
    n_le = 40
    k["lyapunov"](x0, Wd, ad, ed, Q0, num_steps=n_le, checkpoint_interval=20, dt=0.25, tiny=1e-12)[0].block_until_ready()

    def le_job():
        return np.asarray(k["lyapunov"](x0, Wd, ad, ed, Q0, num_steps=n_le, checkpoint_interval=20, dt=0.25, tiny=1e-12)[0])
    nj = max(1, min(workers, 6))
    t0 = time.perf_counter()
    with ThreadPoolExecutor(nj) as pool:
        list(pool.map(lambda _: le_job(), range(nj)))
    le_step = (time.perf_counter() - t0) / (nj * n_le)
    clear_kernel_cache()
    out = {"q": q, "train_s_per_row": per_row, "solve_s": t_solve, "compile_s": t_compile,
           "closed_loop_s_per_step": cl_step, "le_s_per_step": le_step, "device": str(qesn.device)}
    log(f"  q={q}: train {per_row * 1e3:.3f} ms/row ({K} leaks, {qesn.device}), solve {t_solve:.2f}s, "
        f"closed loop {cl_step * 1e3:.3f} ms/step ({workers} concurrent), LE {le_step * 1e3:.2f} ms/step "
        f"({nj} concurrent), first-call compile {t_compile:.0f}s")
    return out


def task_cost(cfg, m, q, n_leaks, n_lambdas, train_lt, n_dims, assumed_val_vpt_lt=2.5, assumed_test_vpt_lt=3.0):
    d, ev = cfg["data"], cfg["evaluation"]
    nl = lyap_steps(cfg)
    rows = max(train_lt) * nl
    n_seg = int(np.ceil(max(train_lt) / d["train"]["length_lt"]))
    t_train = m["train_s_per_row"] * (rows + n_seg * d["washout_lt"] * nl) + m["solve_s"] * len(train_lt) * n_leaks * n_lambdas
    n_val_win = d["val"]["n_traj"] * d["val"]["windows_per_traj"]
    n_test_win = d["test"]["n_traj"] * d["test"]["windows_per_traj"]
    readouts_val = len(train_lt) * n_leaks * n_lambdas
    val_steps = readouts_val * n_val_win * (min(assumed_val_vpt_lt + ev["val_stop_margin_lt"], d["val"]["horizon_lt"]) + 0.5 * ev["chunk_lt"]) * nl
    wash_rows = (n_val_win + n_test_win) * d["washout_lt"] * nl
    t_val = val_steps * m["closed_loop_s_per_step"] + wash_rows * m["train_s_per_row"] * 0.5
    readouts_test = len(train_lt) * n_leaks
    lt = ev["long_term"]
    test_steps = readouts_test * (n_test_win * (min(assumed_test_vpt_lt + ev["test_stop_margin_lt"], d["test"]["horizon_lt"])
                                                + 0.5 * ev["chunk_lt"]) + lt["n_runs"] * lt["length_lt"]) * nl
    le_steps = readouts_test * (ev["les"]["n_steps"] + ev["les"]["burn_in_steps"])
    # the LE runs are the longest jobs; with few readouts they bound the wall time
    t_le = max(le_steps * m["le_s_per_step"], (ev["les"]["n_steps"] + ev["les"]["burn_in_steps"]) * m["le_s_per_step"] * 6)
    t_test = test_steps * m["closed_loop_s_per_step"] + t_le
    return {"train": t_train, "val": t_val, "test": t_test, "compile": m["compile_s"] * 2.5}


def estimate(cfg, measure_qubits=None, remeasure=False, log=print):
    from pipeline.evaluation import default_workers
    A, B = cfg["stages"]["A"], cfg["stages"]["B"]
    qs = sorted(set(A["qubits"]))
    measure = qs if measure_qubits is None else sorted(measure_qubits)
    workers = cfg["evaluation"]["workers"] or default_workers(64)
    dim = max(A["latent_dims"])
    import json, socket
    from pipeline.config import resolve_data
    cache = resolve_data(cfg["output_dir"]) / f"estimate_{socket.gethostname()}.json"
    saved = json.loads(cache.read_text()) if cache.exists() else {}
    meas = {}
    log(f"measuring on this machine ({os.cpu_count()} threads, eval workers {workers}; cached in {cache}) ...")
    for q in measure:
        key = f"q{q}_K{len(A['leak_rates'])}_w{workers}"
        if key in saved and not remeasure:
            meas[q] = saved[key]
            log(f"  q={q}: cached ({meas[q]['train_s_per_row'] * 1e3:.3f} ms/row, closed loop "
                f"{meas[q]['closed_loop_s_per_step'] * 1e3:.3f} ms/step, LE {meas[q]['le_s_per_step'] * 1e3:.2f} ms/step)")
        else:
            meas[q] = saved[key] = _measure(q, len(A["leak_rates"]), dim, workers, log=log)
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(saved, indent=1))

    def m_for(q):
        if q in meas:
            return meas[q]
        ref = min(meas, key=lambda r: abs(r - q))
        f = 2.2 ** (q - ref)
        return {k: (v * f if k.endswith(("_per_row", "_per_step", "solve_s")) else v) for k, v in meas[ref].items()}

    log("\nassumptions: validation forecasts ~2.5 LT + chunk/2, test forecasts ~3 LT + margin + chunk/2 "
        "(early stopping); compile ~2.5x first-call compile per task")
    total = 0.0
    lines = []
    n_A = len(A["latent_dims"]) * len(A["circuits"]) * len(A["seeds"])
    for q in qs:
        c = task_cost(cfg, m_for(q), q, len(A["leak_rates"]), len(A["lambdas"]), A["train_lt"], len(A["latent_dims"]))
        per = sum(c.values())
        total += per * n_A
        lines.append((q, c, per, per * n_A))
    log(f"\nStage A: {n_A * len(qs)} tasks ({n_A} per qubit count)")
    log(f"{'q':>3} {'train':>8} {'val':>8} {'test':>8} {'compile':>8} {'per task':>9} {'all tasks':>10}")
    for q, c, per, tot in lines:
        log(f"{q:>3} {c['train']:8.0f} {c['val']:8.0f} {c['test']:8.0f} {c['compile']:8.0f} {per:8.0f}s {tot / 3600:9.2f}h")
    log(f"Stage A total: {total / 3600:.1f} h")
    # stage B: unknown selection -> assume the most expensive qubit count among the top configs is max(A.q) - 1
    qB = sorted(qs)[-2] if len(qs) > 1 else qs[0]
    cB = task_cost(cfg, m_for(qB), qB, 2, len(B["lambdas"]), B["train_lt"], 1)
    n_B = len(B["latent_dims"]) * B["top_k"] * len(B["seeds"])
    tB = sum(cB.values()) * n_B
    log(f"Stage B (assuming q={qB} configs, {n_B} tasks, lengths {B['train_lt']}): {tB / 3600:.1f} h")
    dims = set(A["latent_dims"]) | set(B["latent_dims"])
    t_prep = 0.06 * len(dims) * cfg["references"]["latent_les"]["n_steps"] + 0.06 * cfg["references"]["ks_les"]["n_steps"] + 600
    log(f"Prepare (once: data, encodings, reference LEs): ~{t_prep / 3600:.1f} h (0.06 s per latent-LE step). Stage C: minutes.")
    D = cfg["stages"]["D"]
    tD = 0.0
    for q in D["qubits"]:
        cD = task_cost(cfg, m_for(q), q, len(D["leak_rates"]), len(D["lambdas"]), D["train_lt"], 1)
        tD += sum(cD.values()) * len(D["latent_dims"]) * len(D["circuits"]) * len(D["seeds"])
    n_D = len(D["latent_dims"]) * len(D["circuits"]) * len(D["seeds"]) * len(D["qubits"])
    log(f"Stage D (metrology ablation, {n_D} tasks): {tD / 3600:.1f} h")
    log("note: per-task costs are measured with C14; the metrology circuits (200-202) cost ~1.35x more per "
        "circuit evaluation (measured at q=12), i.e. ~+10-20% per task")
    log(f"TOTAL (A + B + D): {(total + tB + tD) / 3600:.1f} h on this machine")
    return {"A_hours": total / 3600, "B_hours": tB / 3600, "D_hours": tD / 3600, "measured": meas}
