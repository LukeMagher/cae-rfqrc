"""Which eigendirections of the reservoir Gram matrix carry the forecast skill (Fig. 7b).

For the L10 C14 q10 / q12 reservoirs (seed 0, the same alpha as the paper_v2 tasks) and Legendre degree 5 (3003
features), the leaky-reservoir readout (eps 0.1) is restricted to the top-k eigendirections of G = X^T X:

    W_k = V_k diag(1 / (mu_i + beta)) V_k^T X^T Y,   beta = lambda tr(G) / F,  lambda in LAMBDAS

lambda is chosen per k on validation VPT (ties -> larger lambda) and the selected readout is tested once.
Stability (24 x 30 LT closed loops from validation washouts) is reported for the selected and the tiniest-lambda
readout of every k. Target energy in direction i: e_i(T) = |v_i^T X^T T|^2 / mu_i, for T = Y (next state) and
R = Y - (1 - eps) z (one-step residual).

Data: fine-dt cache (pipeline/configs/fine.yaml), first 8 training trajectories (2000 LT), 72 val / 72 test windows.
Closed loops are batched on the GPU when JAX sees one.

    python analysis/topk_directions.py c140q10 | c140q12 | leg5
    -> data/analysis/topk_directions/topk_directions.jsonl (one row per k), topk_spec_<name>.npz

A repeated calculation replaces its rows of topk_directions.jsonl (same feature map `fm` and same k) and its file
topk_spec_<name>.npz; the rows of the other feature maps are kept.
"""
import json
import os
import sys
import time

import numpy as np

from common import out_path, store
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
import scipy.linalg.blas as blas  # noqa: E402
from scipy.signal import lfilter  # noqa: E402

EPS = 0.1
THR = 0.5
LAMBDAS = [1e-14, 1e-12, 1e-10, 1e-8]
KS = {"c140q10": [10, 30, 100, 300, 1000, 1024],
      "c140q12": [10, 30, 100, 300, 1000, 2000, 4096],
      "leg5": [10, 30, 100, 300, 1000, 2000, 3003]}


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


class Data:
    """Scaled latents of one CAE: training trajectories and validation / test windows."""

    def __init__(self, L, config="fine", n_train=8):
        self.store = store(config)
        self.lat = self.store.latent(L)
        self.L, self.nl, self.nw = int(L), self.lat.n_lyap, self.lat.n_wash
        self.sigma = self.lat.sigma_latent
        self.n_train = n_train
        self.Ztr = np.ascontiguousarray(self.lat.scaled("train")[:n_train])     # (n, T, L), T = nw + rows + 1
        self.rows = self.store.train_rows_per_traj()
        self._win = {}

    def windows(self, split):
        """(washout (n_w, nw, L), targets (n_w, H, L)); the forecast starts from washout[:, -1]."""
        if split not in self._win:
            Z, H = self.lat.scaled(split), self.store.horizon(split)
            wins = self.store.windows(split)
            wash = np.stack([Z[w["traj"], w["start"]:w["start"] + self.nw] for w in wins])
            Y = np.stack([Z[w["traj"], w["start"] + self.nw:w["start"] + self.nw + H] for w in wins])
            self._win[split] = (wash, Y)
        return self._win[split]

    def pool(self, split="val"):
        return self.lat.scaled(split).reshape(-1, self.L)


class FeatureMap:
    """fn(u) -> (F,) float64, pure JAX. ``cost`` = bytes of working memory per sample (sets the batch size)."""

    def __init__(self, fn, F, name, cost, classical):
        self.fn, self.F, self.name, self.cost, self.classical = fn, int(F), name, cost, classical
        self._batched = jax.jit(jax.vmap(fn))
        self._kern = {}

    def chunk(self, budget=768 * 2 ** 20):
        return int(max(16, min(8192, 2 ** int(np.log2(max(budget // self.cost, 1))))))

    def batch(self, U):
        """Features of U (n, L) -> (n, F) on the host (fixed-size chunks, the last one padded)."""
        U = np.asarray(U, dtype=np.float64)
        C = self.chunk()
        out = np.empty((U.shape[0], self.F))
        for s in range(0, U.shape[0], C):
            Uc = U[s:s + C]
            n = Uc.shape[0]
            if n < C:
                Uc = np.concatenate([Uc, np.repeat(Uc[-1:], C - n, axis=0)])
            out[s:s + n] = np.asarray(self._batched(jnp.asarray(Uc)))[:n]
        return out


def make_fm(name, L):
    from QRC.fast_sim import make_probs_fn
    from QRC.unitary import generate_alpha, DEFAULT_LAYERS
    from QRC import archs
    from pipeline.runner import alpha_seed
    if name.startswith("c140q"):
        q = int(name[5:])
        layers = DEFAULT_LAYERS[140]
        seed = alpha_seed({"model": {"alpha_master_seed": 1}}, 140, q, 0)
        alpha = jnp.asarray(generate_alpha(140, q, layers, L, seed, 4 * np.pi))
        probs = make_probs_fn(q, 140, layers)
        return FeatureMap(lambda u: probs(alpha, u), 2 ** q, f"c140-q{q}-s0", 16 * 2 ** q * 12, False)
    if name.startswith("leg"):
        deg = int(name[3:])
        F = archs.n_features(3200 + deg, 0, L)
        f = archs.make_features_fn(0, 3200 + deg)
        return FeatureMap(lambda u: f(None, u), F, f"leg{deg}", 8 * F * (L + 4), True)
    raise ValueError(name)


def _dsyrk(G, X):
    return blas.dsyrk(1.0, X.T, beta=1.0, c=G, trans=0, lower=0, overwrite_c=1)


def gram(fm, data, eps):
    """Leaky-reservoir normal equations G = X^T X, X^T Y and X^T R (states from x = 0 at each washout start)."""
    F, L = fm.F, data.L
    G = np.zeros((F, F), order="F")
    BY, BR = np.zeros((F, L)), np.zeros((F, L))
    yy = rr = 0.0
    n = 0
    for i in range(data.n_train):
        Z = data.Ztr[i]
        P = fm.batch(Z[:data.nw + data.rows])
        X = np.ascontiguousarray(lfilter([eps], [1.0, -(1.0 - eps)], P, axis=0)[data.nw:])
        Y = Z[data.nw + 1:data.nw + data.rows + 1]
        R = Y - (1.0 - eps) * Z[data.nw:data.nw + data.rows]
        G = _dsyrk(G, X)
        BY += X.T @ Y
        BR += X.T @ R
        yy += float((Y ** 2).sum())
        rr += float((R ** 2).sum())
        n += len(Y)
        del X, P
    return G, BY, BR, yy, rr, n


def washout_states(fm, wash, eps):
    """Leaky reservoir states at the end of each washout window (from x = 0): (n_w, F)."""
    T = wash.shape[1]
    wts = eps * (1.0 - eps) ** np.arange(T - 1, -1, -1)
    return np.stack([wts @ fm.batch(w) for w in wash])


def _kernel(fm, n_steps):
    if n_steps not in fm._kern:
        phi = jax.vmap(jax.vmap(fm.fn))                  # (S, n_w, L) -> (S, n_w, F)

        @jax.jit
        def run(x, W, a, b):                             # a = 1 - eps, b = eps; x: (S, n_w, F)
            def body(x, _):
                y = jnp.einsum("swf,sfl->swl", x, W)
                x = a[:, None, None] * x + b[:, None, None] * phi(y)
                return x, y
            return jax.lax.scan(body, x, None, length=n_steps)
        fm._kern[n_steps] = run
    return fm._kern[n_steps]


def slots(fm, n_w, target=288):
    """Readouts advanced together by one kernel call (about ``target`` trajectories for circuits)."""
    if fm.classical:
        return int(max(1, min(16, (256 * 2 ** 20) // (fm.cost * n_w))))
    return int(max(1, target // n_w))


def closed_loop(fm, readouts, Y, data, x0):
    """VPT (R, n_w) in LT and censoring flags of R leaky readouts (dicts with W, eps) on n_w windows, from the
    end-of-washout states x0 (n_w, F). S readouts share one kernel call of one LT; a readout leaves its slot once all
    its windows have crossed the threshold."""
    R, (n_w, H, L) = len(readouts), Y.shape
    nl = data.nl
    n_chunks = int(np.ceil(H / nl))
    S = slots(fm, n_w)
    run = _kernel(fm, nl)
    vpt = np.full((R, n_w), np.nan)
    cens = np.zeros((R, n_w), bool)
    crossed = np.full((R, n_w), -1)

    def coef(r):
        e = float(readouts[r]["eps"])
        return 1.0 - e, e

    pending = list(range(R))
    slot_r = [pending.pop(0) if pending else None for _ in range(S)]
    slot_c = [0] * S
    state = np.stack([np.array(x0, dtype=np.float64) for _ in slot_r])
    W = np.stack([readouts[r if r is not None else 0]["W"] for r in slot_r])
    ab = np.array([coef(r if r is not None else 0) for r in slot_r])
    W_d, dirty = jnp.asarray(W), False
    while any(r is not None for r in slot_r):
        if dirty:
            W_d, dirty = jnp.asarray(W), False
        st, Z = run(jnp.asarray(state), W_d, jnp.asarray(ab[:, 0]), jnp.asarray(ab[:, 1]))
        state = np.array(st)
        Z = np.asarray(Z)                                                 # (nl, S, n_w, L)
        for s_, r in enumerate(slot_r):
            if r is None:
                continue
            n0 = slot_c[s_] * nl
            n1 = min(n0 + nl, H)
            Zc = np.transpose(Z[:n1 - n0, s_], (1, 0, 2))               # (n_w, t, L)
            err = np.sqrt(np.mean((Zc - Y[:, n0:n1]) ** 2, axis=-1)) / data.sigma
            bad = ~(err <= THR)                                           # NaN / inf count as crossed
            first = np.where(bad.any(-1), n0 + bad.argmax(-1), -1)
            crossed[r] = np.where((crossed[r] < 0) & (first >= 0), first, crossed[r])
            slot_c[s_] += 1
            if slot_c[s_] >= n_chunks or (crossed[r] >= 0).all():
                vpt[r] = np.where(crossed[r] >= 0, crossed[r], H) / nl
                cens[r] = crossed[r] < 0
                nxt = pending.pop(0) if pending else None
                slot_r[s_], slot_c[s_] = nxt, 0
                if nxt is not None:
                    state[s_], W[s_], ab[s_] = np.array(x0, dtype=np.float64), readouts[nxt]["W"], coef(nxt)
                    dirty = True
        state = np.where(np.isfinite(state), state, 0.0)
    return vpt, cens


def stability(fm, readouts, data, x0, length_lt=30, discard_lt=5, n_runs=24):
    """Long closed loops from the first n_runs validation windows: share of runs on the attractor
    (pipeline.metrics.run_is_stable) and median latent W1, per readout."""
    from pipeline import metrics as M
    n_runs = min(n_runs, x0.shape[0])
    ref = M.latent_stats(data.pool("val"), 1000)
    run = _kernel(fm, data.nl)
    W = jnp.asarray(np.stack([r["W"] for r in readouts]))
    e = np.array([float(r["eps"]) for r in readouts])
    a, b = jnp.asarray(1.0 - e), jnp.asarray(e)
    state = jnp.asarray(np.stack([x0[:n_runs] for _ in e]))
    out = []
    for _ in range(int(length_lt)):
        state, Z = run(state, W, a, b)
        out.append(np.asarray(Z))
    Zl = np.concatenate(out)[int(discard_lt * data.nl):]                 # (T, R, n_runs, L)
    res = []
    for r in range(len(readouts)):
        runs = [M.run_stability(Zl[:, r, j], ref) for j in range(n_runs)]
        w1 = np.array([x["w1"] for x in runs])
        res.append({"stable_frac": float(np.mean([M.run_is_stable(x) for x in runs])),
                    "finite_frac": float(np.mean([x["finite"] for x in runs])),
                    "w1_median": float(np.median(w1[np.isfinite(w1)])) if np.isfinite(w1).any() else float("inf")})
    return res


def write_rows(path, rows, key=("fm", "k")):
    """Write `rows` into the JSON-lines file `path`. A row replaces the stored row with the same feature map and the
    same number of directions (`key`), at its position; every other stored row keeps its text and its position; rows
    with a new key are appended. If the file holds several rows with a key of `rows`, the first is replaced and the
    others are removed. The file is written under a temporary name and renamed when complete."""
    new = {tuple(r[c] for c in key): json.dumps(r) for r in rows}
    lines, done = [], set()
    if path.exists():
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            old = json.loads(line)
            k = tuple(old.get(c) for c in key)
            if k not in new:
                lines.append(line)
            elif k not in done:
                lines.append(new[k])
                done.add(k)
    lines += [text for k, text in new.items() if k not in done]
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(line + "\n" for line in lines))
    os.replace(tmp, path)


def main(name):
    t0 = time.perf_counter()
    data = Data(10)
    fm = make_fm(name, 10)
    ks = KS[name]
    log(f"{fm.name} F {fm.F} eps {EPS} k {ks}")
    G, BY, BR, yy, rr, n = gram(fm, data, EPS)
    t_gram = time.perf_counter() - t0
    mu, V = np.linalg.eigh(G, UPLO="U")
    order = np.argsort(mu)[::-1]
    mu, V = mu[order], V[:, order]
    cY, cR = V.T @ BY, V.T @ BR                                    # coordinates of X^T T in the eigenbasis
    pos = mu > 0
    eY = np.where(pos[:, None], cY ** 2 / np.where(pos, mu, 1)[:, None], 0.0)
    eR = np.where(pos[:, None], cR ** 2 / np.where(pos, mu, 1)[:, None], 0.0)
    log(f"gram {t_gram:.0f}s; explained Y {eY.sum() / yy:.6f} R {eR.sum() / rr:.6f}")
    scale = float(np.trace(G)) / fm.F

    readouts = []
    for k in ks:
        for lam in LAMBDAS:
            d = 1.0 / (mu[:k] + lam * scale)
            readouts.append({"W": V[:, :k] @ (d[:, None] * cY[:k]), "eps": EPS})
    wash_v, Y_v = data.windows("val")
    x0_v = washout_states(fm, wash_v, EPS)
    v, _ = closed_loop(fm, readouts, Y_v, data, x0_v)
    val = v.reshape(len(ks), len(LAMBDAS), -1)                     # (k, lambda, window)
    m = val.mean(-1)
    sel = []
    for a in range(len(ks)):
        best = np.flatnonzero(m[a] >= m[a].max() - 1e-12)
        sel.append(int(best[np.argmax(np.asarray(LAMBDAS)[best])]))
    stab_ro = []
    for a in range(len(ks)):
        stab_ro += [readouts[a * len(LAMBDAS) + sel[a]], readouts[a * len(LAMBDAS)]]
    st = stability(fm, stab_ro, data, x0_v)
    wash_t, Y_t = data.windows("test")
    x0_t = washout_states(fm, wash_t, EPS)
    vt, ct = closed_loop(fm, [readouts[a * len(LAMBDAS) + sel[a]] for a in range(len(ks))], Y_t, data, x0_t)
    rows = []
    for a, k in enumerate(ks):
        s_sel, s_tiny = st[2 * a], st[2 * a + 1]
        rows.append({"fm": fm.name, "F": fm.F, "L": 10, "eps": EPS, "k": int(k),
                     "mu_k": float(mu[k - 1]), "mu_k_rel": float(mu[k - 1] / mu[0]),
                     "lambda": LAMBDAS[sel[a]], "val_vpt": float(m[a, sel[a]]), "val_by_lambda": m[a].round(3).tolist(),
                     "val_windows": val[a, sel[a]].round(4).tolist(),
                     "stable": s_sel["stable_frac"], "finite": s_sel["finite_frac"], "w1": s_sel["w1_median"],
                     "val_vpt_tiny": float(m[a, 0]), "stable_tiny": s_tiny["stable_frac"], "w1_tiny": s_tiny["w1_median"],
                     "test_vpt": float(vt[a].mean()), "test_windows": vt[a].round(4).tolist(), "test_cens": int(ct[a].sum()),
                     "energy_Y_topk": float(eY[:k].sum() / yy), "energy_R_topk": float(eR[:k].sum() / rr),
                     "n_train_rows": n, "t_gram": t_gram})
        r = rows[-1]
        log(f"{fm.name} k {k:5d} mu_k/mu_1 {r['mu_k_rel']:.1e} lam {r['lambda']:.0e} val {r['val_vpt']:.2f} "
            f"stable {r['stable']:.2f} test {r['test_vpt']:.2f}")
    write_rows(out_path("topk_directions", "topk_directions.jsonl"), rows)
    np.savez_compressed(out_path("topk_directions", f"topk_spec_{name}.npz"), mu=mu, eY=eY, eR=eR, cY=cY, cR=cR,
                        yy=yy, rr=rr, n=n, eps=EPS, ks=np.array(ks), lambdas=np.array(LAMBDAS), val=val,
                        sel=np.array(sel), test=vt, F=fm.F, name=fm.name)
    log(f"done {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1])
