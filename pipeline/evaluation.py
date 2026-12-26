"""Validation and test evaluation of trained readouts on windows of independent trajectories.

Same building blocks as QRC.evaluation (shared washouts, one compiled single-trajectory kernel
called from a thread pool), generalised to windows taken from many trajectories, plus:

* Early stopping. A closed loop runs in chunks of evaluation.chunk_lt Lyapunov times and stops
  ``stop_margin`` LT after the latent NRMSE first exceeds the threshold. VPT only depends on the
  forecast up to that point, so validation costs ~VPT instead of the whole horizon. Results do not
  depend on the chunking or the number of threads (each job runs the same compiled kernel).
* Validation returns per-window latent VPTs for every readout (all leak rates x lambdas x lengths)
  and the teacher-forced one-step NRMSE on the last washout rows.
* Test runs, per selected readout: forecasts on every test window (latent VPT, plus decoded VPT
  against the decoded true latents and physical VPT against the true KS field), ``n_runs`` long
  closed loops started from different test trajectories (long-term statistics), and one
  Lyapunov run (finite-time spectrum compared with the latent reference distribution).
"""
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import jax

from pipeline import metrics as M
from pipeline.lyapunov import blocks_from_checkpoints, compare_spectra
from QRC.qrc_SGD_new import _lyapunov_Q0


def default_workers(n_jobs):
    """Thread-pool size for concurrent closed loops: about 2/3 of the logical cores (measured optimum)."""
    return int(max(1, min(n_jobs, (2 * (os.cpu_count() or 3)) // 3)))


class Evaluator:
    def __init__(self, qesn, alpha, latent, cfg, workers=None, log=print):
        self.qesn, self.alpha, self.latent, self.cfg, self.log = qesn, alpha, latent, cfg, log
        ev = cfg["evaluation"]
        self.ev = ev
        self.n_lyap = latent.n_lyap
        self.thr = float(ev["vpt_threshold"])
        self.chunk = max(1, int(round(ev["chunk_lt"] * self.n_lyap)))
        self.sigma = latent.sigma_latent
        self.workers = ev.get("workers") if workers is None else workers
        self.seq = qesn.seq_device
        self.kern = qesn.kernels
        self.alpha_seq = qesn._check_alpha(alpha, self.seq)

    def _put(self, a):
        return jax.device_put(np.asarray(a, dtype=np.float64), self.seq)

    def _pool(self, jobs):
        """Run callables concurrently (longest first is the caller's job); returns results in order."""
        workers = default_workers(len(jobs)) if self.workers in (None, "None") else int(self.workers)
        if workers <= 1 or len(jobs) <= 1:
            return [j() for j in jobs]
        with ThreadPoolExecutor(workers) as pool:
            futures = [pool.submit(j) for j in jobs]
            return [f.result() for f in futures]

    # ------------------------------------------------------------------ washouts
    def washouts(self, wdata, leaks, onestep_rows=0):
        """End-of-washout states for every (window, leak) from x = 0, one batched open loop per
        window (the circuit outputs are shared by all leak rates). With onestep_rows > 0, also the
        states after the last onestep_rows washout inputs (for the teacher-forced error)."""
        leaks = np.asarray(leaks, dtype=np.float64)
        N = self.qesn.N_units
        x_end, x_last = {}, {}
        for w, U_wash, _ in wdata:
            n1 = U_wash.shape[0] - onestep_rows
            x, _ = self.qesn._open_loop(U_wash[:n1], np.zeros(N), self.alpha, leak_rates=leaks)
            if onestep_rows:
                x, X = self.qesn._open_loop(U_wash[n1:], np.asarray(x), self.alpha, leak_rates=leaks,
                                            return_states=True)
                x_last[w["id"]] = X                          # (onestep_rows, K, N)
            x = np.asarray(x)
            for k, l in enumerate(leaks):
                x_end[w["id"], float(l)] = x[k]
        return x_end, x_last

    # ------------------------------------------------------------------ closed loops
    def forecast(self, x0_d, W_d, eps_d, target, margin_steps):
        """Closed loop of up to len(target) outputs (y_0 = x0 W first), in chunks; stops
        margin_steps after the latent error first exceeds the threshold (None: full horizon).
        Returns (Yh, index of first crossing or None)."""
        H = target.shape[0]
        ys, n, crossed, x = [], 0, None, x0_d
        while n < H:
            x, _, Y = self.kern["closed_loop"](x, W_d, self.alpha_seq, eps_d, n_steps=self.chunk)
            Y = np.asarray(Y)
            Y = (Y if n == 0 else Y[1:])[:H - n]
            if crossed is None:
                above = np.nonzero(M.nrmse(target[n:n + len(Y)], Y, self.sigma) > self.thr)[0]
                if above.size:
                    crossed = n + int(above[0])
            ys.append(Y)
            n += len(Y)
            if margin_steps is not None and crossed is not None and n > crossed + margin_steps:
                break
        return np.concatenate(ys), crossed

    def _vpt(self, crossed, n_run, H):
        if crossed is not None:
            return crossed / self.n_lyap, False
        return n_run / self.n_lyap, n_run >= H

    # ------------------------------------------------------------------ validation
    def validate(self, readouts, split="val"):
        """readouts: list of dicts {key, W, leak}. Returns {key: {vpt (n_win,), censored, onestep}}."""
        t0 = time.perf_counter()
        wdata = self.latent.window_data(split)
        leaks = sorted({float(r["leak"]) for r in readouts})
        n_os = int(self.ev.get("onestep_rows", 0))
        x_end, x_last = self.washouts(wdata, leaks, n_os)
        t_wash = time.perf_counter() - t0
        margin = int(round(self.ev["val_stop_margin_lt"] * self.n_lyap))
        H = self.latent.store.horizon(split)
        W_d = [self._put(r["W"]) for r in readouts]
        eps_d = {l: self._put(l) for l in leaks}
        x0_d = {k: self._put(v) for k, v in x_end.items()}

        jobs, index = [], []
        for r, ro in enumerate(readouts):
            for w, _, Y in wdata:
                l = float(ro["leak"])
                jobs.append(lambda r=r, w=w, Y=Y, l=l: self.forecast(x0_d[w["id"], l], W_d[r], eps_d[l], Y, margin))
                index.append((r, w["id"]))
        res = self._pool(jobs)
        out = {}
        n_win = len(wdata)
        for r, ro in enumerate(readouts):
            out[ro["key"]] = {"vpt": np.zeros(n_win), "censored": np.zeros(n_win, bool), "steps": 0}
        for (r, wid), (Yh, crossed) in zip(index, res):
            o = out[readouts[r]["key"]]
            j = [w["id"] for w, _, _ in wdata].index(wid)
            o["vpt"][j], o["censored"][j] = self._vpt(crossed, len(Yh), H)
            o["steps"] += len(Yh)
        if n_os:
            for r, ro in enumerate(readouts):
                k = leaks.index(float(ro["leak"]))
                err = []
                for w, U_wash, Y in wdata:
                    Yh = x_last[w["id"]][:, k, :] @ ro["W"]
                    tgt = np.vstack([U_wash[U_wash.shape[0] - n_os + 1:], Y[:1]])
                    err.append(M.nrmse(tgt, Yh, self.sigma))
                out[ro["key"]]["onestep"] = float(np.mean(np.concatenate(err)))
        self.log(f"  validation: {len(readouts)} readouts x {n_win} windows, washouts {t_wash:.1f}s, "
                 f"total {time.perf_counter() - t0:.1f}s, {sum(o['steps'] for o in out.values())} closed-loop steps")
        return out

    # ------------------------------------------------------------------ stability screen (validation data)
    def screen(self, readouts, scr):
        """Short closed loops started from validation washouts, to reject readouts whose long-term dynamics
        leave the attractor before one is selected. readouts: list of dicts {key, W, leak}. scr: config
        evaluation.stability_screen. Returns {key: {"pass": bool, "runs": [run_stability dicts]}}."""
        t0 = time.perf_counter()
        lat, st = self.latent, self.latent.store
        wpt = st.d["val"]["windows_per_traj"]
        ids = [i * wpt for i in range(int(scr["n_runs"]))]               # window 0 of distinct trajectories
        wdata = [wd for wd in lat.window_data("val") if wd[0]["id"] in ids]
        leaks = sorted({float(r["leak"]) for r in readouts})
        x_end, _ = self.washouts(wdata, leaks)
        n_steps = int(scr["length_lt"] * self.n_lyap)
        n_disc = int(scr["discard_lt"] * self.n_lyap)
        if getattr(lat, "_val_ref", None) is None:
            lat._val_ref = M.latent_stats(lat.scaled("val").reshape(-1, lat.L), int(self.cfg["references"]["lt_quantiles"]))
        ref = lat._val_ref
        W_d = [self._put(r["W"]) for r in readouts]
        eps_d = {l: self._put(l) for l in leaks}
        x0_d = {k: self._put(v) for k, v in x_end.items()}
        jobs, index = [], []
        for r, ro in enumerate(readouts):
            l = float(ro["leak"])
            for w, _, _ in wdata:
                jobs.append(lambda r=r, w=w, l=l: np.asarray(
                    self.kern["closed_loop"](x0_d[w["id"], l], W_d[r], self.alpha_seq, eps_d[l], n_steps=n_steps - 1)[2]))
                index.append(r)
        res = self._pool(jobs)
        runs = {}
        for r, Y in zip(index, res):
            runs.setdefault(r, []).append(M.run_stability(Y[n_disc:], ref))
        th = {k: scr[k] for k in M.STABILITY_DEFAULTS if k in scr}
        out = {ro["key"]: {"pass": all(M.run_is_stable(x, th) for x in runs[r]), "runs": runs[r]}
               for r, ro in enumerate(readouts)}
        self.log(f"  stability screen: {len(readouts)} readouts x {len(wdata)} runs of {scr['length_lt']} LT, "
                 f"{sum(o['pass'] for o in out.values())} pass, {time.perf_counter() - t0:.1f}s")
        return out

    # ------------------------------------------------------------------ test
    def test(self, readouts, lt_ref, latent_le_ref):
        """Full test protocol for the selected readouts (list of dicts {key, W, leak})."""
        t0 = time.perf_counter()
        st, lat = self.latent.store, self.latent
        wdata = lat.window_data("test")
        leaks = sorted({float(r["leak"]) for r in readouts})
        x_end, _ = self.washouts(wdata, leaks)
        H = st.horizon("test")
        margin = self.ev["test_stop_margin_lt"]
        margin = None if margin is None else int(round(margin * self.n_lyap))
        lt = self.ev["long_term"]
        lt_steps = int(lt["length_lt"] * self.n_lyap)
        lt_discard = int(lt["discard_lt"] * self.n_lyap)
        wpt = st.d["test"]["windows_per_traj"]
        lt_windows = [i * wpt for i in range(lt["n_runs"])]          # window 0 of trajectories 0..n_runs-1
        le_window = lt["n_runs"] * wpt                                # window 0 of the next trajectory
        les = self.ev["les"]
        le_total = les["burn_in_steps"] + les["n_steps"]
        m_le = int(les["n_exponents"])
        Q0 = _lyapunov_Q0(self.qesn.N_units, min(m_le, self.qesn.N_units), int(les["seed"]), self.seq)
        dt = st.ks_cfg["dt"]

        W_d = [self._put(r["W"]) for r in readouts]
        eps_d = {l: self._put(l) for l in leaks}
        x0_d = {k: self._put(v) for k, v in x_end.items()}

        def lt_job(r, wid):
            l = float(readouts[r]["leak"])
            _, _, Y = self.kern["closed_loop"](x0_d[wid, l], W_d[r], self.alpha_seq, eps_d[l], n_steps=lt_steps - 1)
            return np.asarray(Y)

        def le_job(r):
            l = float(readouts[r]["leak"])
            le, cps, _ = self.kern["lyapunov"](x0_d[le_window, l], W_d[r], self.alpha_seq, eps_d[l], Q0,
                                               num_steps=le_total, checkpoint_interval=les["block_steps"],
                                               dt=float(dt), tiny=1e-12)
            return np.asarray(cps)

        jobs, index = [], []
        for r in range(len(readouts)):                 # longest jobs first
            jobs.append(lambda r=r: le_job(r)); index.append((r, "le", None))
            for wid in lt_windows:
                jobs.append(lambda r=r, wid=wid: lt_job(r, wid)); index.append((r, "lt", wid))
        for r, ro in enumerate(readouts):
            for w, _, Y in wdata:
                l = float(ro["leak"])
                jobs.append(lambda r=r, w=w, Y=Y, l=l: self.forecast(x0_d[w["id"], l], W_d[r], eps_d[l], Y, margin))
                index.append((r, "win", w["id"]))
        res = self._pool(jobs)
        t_loops = time.perf_counter() - t0

        per = [{"win": {}, "lt": {}, "le": None} for _ in readouts]
        for (r, kind, wid), v in zip(index, res):
            if kind == "le":
                per[r]["le"] = v
            else:
                per[r][kind][wid] = v

        truth_dec = self._decoded_targets(wdata)
        from pipeline.longterm import longterm_metrics
        from pipeline.references import long_term_reference2
        ref2 = long_term_reference2(lat)
        phys = st.phys("test")
        n_q = self.cfg["references"]["lt_quantiles"]
        n_modes = self.cfg["references"]["spectrum_modes"]
        out = {}
        for r, ro in enumerate(readouts):
            res_r = {}
            # ---- forecasts on test windows
            n_win = len(wdata)
            v_lat, v_dec, v_phy = np.zeros(n_win), np.zeros(n_win), np.zeros(n_win)
            c_lat, c_dec, c_phy = (np.zeros(n_win, bool) for _ in range(3))
            curve = np.full((n_win, int(st.d["test"]["horizon_lt"]) + 1), np.nan)
            Yh_all = [per[r]["win"][w["id"]][0] for w, _, _ in wdata]
            dec_all = lat.decode(np.concatenate(Yh_all)).astype(np.float64)
            off = 0
            for j, (w, _, Y) in enumerate(wdata):
                Yh, crossed = per[r]["win"][w["id"]]
                n = len(Yh)
                v_lat[j], c_lat[j] = self._vpt(crossed, n, H)
                e_lat = M.nrmse(Y[:n], Yh, self.sigma)
                idx = np.arange(0, n, self.n_lyap)
                curve[j, :len(idx)] = e_lat[idx]
                Ud = dec_all[off:off + n]
                off += n
                s = w["start"] + st.n_wash
                v_dec[j], c_dec[j] = M.vpt_from_error(M.nrmse(truth_dec[w["id"]][:n], Ud, lat.sigma_u), self.thr, self.n_lyap)
                v_phy[j], c_phy[j] = M.vpt_from_error(M.nrmse(phys[w["traj"], s:s + n], Ud, lat.sigma_u), self.thr, self.n_lyap)
            res_r.update(vpt_latent=v_lat, vpt_decoded=v_dec, vpt_physical=v_phy, cens_latent=c_lat,
                         cens_decoded=c_dec, cens_physical=c_phy, err_curve=curve)

            # ---- long-term statistics
            runs = [per[r]["lt"][wid][lt_discard:] for wid in lt_windows]
            pool = np.concatenate(runs)
            lt_lat = M.latent_compare(M.latent_stats(pool, n_q), lt_ref["ref_latent"])
            per_run = [M.latent_compare(M.latent_stats(x, n_q), lt_ref["ref_latent"])["lt_w1_latent"] for x in runs]
            U_lt = lat.decode(pool)
            lt_phys = M.physical_compare(M.physical_stats(U_lt, n_q, n_modes, frame_stride=2), lt_ref["ref_phys"])
            res_r["long_term"] = {**{k: v for k, v in lt_lat.items() if np.isscalar(v)}, **lt_phys,
                                  "lt_w1_latent_runs_sd": float(np.std(per_run)),
                                  "lt_finite": int(np.all(np.isfinite(pool)))}
            res_r["lt_w1_latent_dims"] = lt_lat["lt_w1_latent_dims"]
            res_r["lt_v2"] = longterm_metrics(runs, lat, ref2, self.cfg)     # per-run stability + v2 statistics

            # ---- Lyapunov spectrum
            cps = per[r]["le"]
            blocks = blocks_from_checkpoints(cps)
            n_burn = les["burn_in_steps"] // les["block_steps"]
            q_blocks = blocks[n_burn:]
            ref_logs = latent_le_ref["logs"]
            res_r["les"] = compare_spectra(q_blocks, les["block_steps"] * dt, ref_logs, float(latent_le_ref["T"]))
            res_r["le_checkpoints"] = cps
            out[ro["key"]] = res_r
        self.log(f"  test: {len(readouts)} readouts, closed loops {t_loops:.1f}s, total {time.perf_counter() - t0:.1f}s")
        return out

    def _decoded_targets(self, wdata):
        """Decoded true latent targets per test window (cached on the LatentData object)."""
        cache = getattr(self.latent, "_decoded_test", None)
        if cache is None:
            Y = np.concatenate([Y for _, _, Y in wdata])
            D = self.latent.decode(Y)                   # float32: ~250 MB for the default test split
            cache, off = {}, 0
            for w, _, Yw in wdata:
                cache[w["id"]] = D[off:off + len(Yw)]
                off += len(Yw)
            self.latent._decoded_test = cache
        return cache
