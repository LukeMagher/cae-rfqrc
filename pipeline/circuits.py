"""Stage C: feature-map (circuit) analysis on KS-encoded inputs.

For each (latent dim L, circuit, qubits, seed) the reservoir circuit with the *same* alpha as the
stage-A task is applied to n_inputs validation inputs (scaled exactly as the reservoir sees them).

Note on what can depend on the circuit: the state is |psi(u)> = U(alpha) V(u)|0> with a fixed
U(alpha), so the state fidelity |<psi(u)|psi(u')>|^2 = |<0|V(u)^dag V(u')|0>|^2 does not depend on
the parametrised block at all (only on the encoding V). The reservoir, however, reads the
computational-basis probabilities p(u) = |psi(u)|^2, and these do depend on U(alpha). So:

  encoding kernel        enc_fid_mean / enc_fid_var: state fidelities between inputs (encoding only)
  feature kernel         cosine similarity of the probability vectors p(u), p(u') (what the linear
                         readout sees): mean / variance over input pairs (concentration), and the
                         classical (Bhattacharyya) fidelity
  input geometry         Spearman correlation of input distance vs feature cosine similarity, and the
                         decay length d0 of a Gaussian fit c(d) = c_inf + (1 - c_inf) exp(-d^2/2 d0^2)
  feature dimension      participation ratio of the centred probability features
  expressibility         Sim et al. (2019): for a few fixed inputs, fidelities between states with
                         independently drawn alpha ~ U(0, alpha_range), KL divergence from the Haar
                         fidelity distribution (expr_kl, lower = more expressive) and W1 of log10 F
  entanglement           mean Meyer-Wallach Q of the states psi(u) (fixed alpha)
  input sensitivity      quantum Fisher information of |psi(u)> with respect to the input u,
                         F_Q = 4 Re(<d_i psi|d_j psi> - <d_i psi|psi><psi|d_j psi>), and the
                         classical Fisher information of the readout probabilities,
                         F_C = sum_k d_i p_k d_j p_k / p_k (what a full-probability readout can
                         use; F_C <= F_Q). Reported per input direction (trace / d) and for the
                         equal-weight direction (the metrology paper's "scalar QFI"); the ratio
                         F_C / F_Q says how much of the state's input sensitivity is visible in
                         computational-basis probabilities (GHZ-type phase sensitivity is not)
  generalisation probe   memoryless reservoir (leak 1) + ridge on p(u) predicting the next latent
                         state: one-step NRMSE on training inputs and on validation inputs, with
                         lambda chosen on validation, and their ratio (the generalisation gap)

These are cheap (seconds per row) and are joined with the stage-A results in the analysis.
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import curve_fit
from scipy.stats import spearmanr

from pipeline.runner import alpha_seed

jax.config.update("jax_enable_x64", True)


def haar_fidelity_quantile(p, N):
    """Inverse CDF of the Haar fidelity distribution P(F) = (N-1)(1-F)^(N-2)."""
    return 1.0 - (1.0 - np.asarray(p)) ** (1.0 / (N - 1))


def meyer_wallach(states, q):
    """Mean Meyer-Wallach entanglement Q = 2 (1 - mean_k tr rho_k^2) over states (n, 2^q)."""
    Qs = []
    for psi in states:
        pur = 0.0
        for k in range(q):
            a = psi.reshape(2 ** k, 2, 2 ** (q - k - 1))
            rho = np.einsum("aib,ajb->ij", a, a.conj())
            pur += np.real(np.trace(rho @ rho))
        Qs.append(2.0 * (1.0 - pur / q))
    return float(np.mean(Qs))


def participation_ratio(F):
    """(sum l)^2 / sum l^2 of the eigenvalues of a PSD matrix, from its trace and Frobenius norm."""
    return float(np.trace(F) ** 2 / np.sum(F * F))


def _offdiag(M):
    return M[np.triu_indices(M.shape[0], 1)]


def _haar_kl(f, N, bins):
    edges = np.linspace(0, 1, bins + 1)
    p, _ = np.histogram(f, bins=edges)
    p = p / p.sum()
    h = (1 - edges[:-1]) ** (N - 1) - (1 - edges[1:]) ** (N - 1)
    eps = 1e-12
    return float(np.sum(np.where(p > 0, p * np.log((p + eps) / (h + eps)), 0.0)))


def _haar_logfid_w1(f, N):
    lev = (np.arange(1000) + 0.5) / 1000
    return float(np.mean(np.abs(np.log10(np.quantile(f, lev) + 1e-300) - np.log10(haar_fidelity_quantile(lev, N)))))


def analyse(states, inputs, q, bins=75, expr_states=None):
    """states: (n, 2^q) statevectors of the inputs (fixed alpha); inputs: (n, L);
    expr_states: (n_u, n_alpha, 2^q) states for a few inputs with random alphas (expressibility)."""
    N = 2 ** q
    S = np.asarray(states)
    out = {}
    f = _offdiag(np.abs(S @ S.conj().T) ** 2)
    out.update(enc_fid_mean=float(f.mean()), enc_fid_var=float(f.var()))
    P = np.abs(S) ** 2
    nrm = np.linalg.norm(P, axis=1)
    cos = _offdiag((P @ P.T) / np.outer(nrm, nrm))
    bc = _offdiag(np.sqrt(P) @ np.sqrt(P).T) ** 2
    out.update(feat_cos_mean=float(cos.mean()), feat_cos_var=float(cos.var()),
               log10_feat_cos_var=float(np.log10(cos.var() + 1e-300)),
               feat_bc_mean=float(bc.mean()), feat_bc_var=float(bc.var()),
               feat_ipr=float(np.mean(np.sum(P ** 2, axis=1)) * N))     # 2 for Porter-Thomas (Haar)
    D = _offdiag(np.sqrt(((inputs[:, None, :] - inputs[None, :, :]) ** 2).sum(-1)))
    out["dist_cos_spearman"] = float(spearmanr(D, cos).statistic)
    try:
        model = lambda d, cinf, d0: cinf + (1 - cinf) * np.exp(-d ** 2 / (2 * d0 ** 2))
        (cinf, d0), _ = curve_fit(model, D, cos, p0=(cos.mean(), np.median(D)), bounds=([0, 1e-6], [1, 10 * D.max()]),
                                  maxfev=5000)
        out.update(decay_d0=float(d0), decay_cinf=float(cinf), decay_d0_rel=float(d0 / np.median(D)))
    except Exception:
        out.update(decay_d0=np.nan, decay_cinf=np.nan, decay_d0_rel=np.nan)
    Pc = P - P.mean(0)
    out["feat_pr_centred"] = participation_ratio(Pc @ Pc.T)
    out["feat_pr_centred_frac"] = out["feat_pr_centred"] / min(N, P.shape[0] - 1)
    out["meyer_wallach"] = meyer_wallach(S, q)
    if expr_states is not None:
        E = np.asarray(expr_states)
        fe = np.concatenate([_offdiag(np.abs(E[i] @ E[i].conj().T) ** 2) for i in range(E.shape[0])])
        out.update(expr_kl=_haar_kl(fe, N, bins), expr_logfid_w1=_haar_logfid_w1(fe, N),
                   expr_fid_mean_haar_ratio=float(fe.mean() * N))
    return out


def fisher_information(jac_fn, alpha, inputs):
    """Mean QFI / CFI w.r.t. the input over `inputs` (n, d). jac_fn(alpha, u) -> (psi, dpsi/du)."""
    qt, qe, ct, ce = [], [], [], []
    for u in inputs:
        psi, J = jac_fn(alpha, u)
        psi, J = np.asarray(psi), np.asarray(J)                # (N,), (N, d)
        d = J.shape[1]
        ov = psi.conj() @ J                                     # <psi|d_j psi>
        F_Q = 4 * np.real(J.conj().T @ J - np.outer(ov.conj(), ov))
        p = np.abs(psi) ** 2
        dp = 2 * np.real(psi.conj()[:, None] * J)              # d_j p_k
        keep = p > 1e-14
        F_C = (dp[keep] / p[keep, None]).T @ dp[keep]
        v = np.full(d, 1 / np.sqrt(d))
        qt.append(np.trace(F_Q) / d); qe.append(v @ F_Q @ v)
        ct.append(np.trace(F_C) / d); ce.append(v @ F_C @ v)
    return {"qfi_mean": float(np.mean(qt)), "qfi_equal": float(np.mean(qe)), "cfi_mean": float(np.mean(ct)),
            "cfi_equal": float(np.mean(ce)), "cfi_over_qfi": float(np.mean(ct) / np.mean(qt))}


def generalisation_probe(P_tr, Y_tr, P_va, Y_va, sigma, lambdas=10.0 ** np.arange(-12, 1)):
    """Kernel (dual) ridge on probability features: one-step NRMSE on train and val inputs for the
    lambda (relative to tr(K)/n) that is best on validation."""
    K = P_tr @ P_tr.T
    Kva = P_va @ P_tr.T
    lam, V = np.linalg.eigh(K)
    lam = np.clip(lam, 0, None)
    VY = V.T @ Y_tr
    scale = np.trace(K) / K.shape[0]
    best = None
    for l in lambdas:
        A = V @ (VY / (lam + l * scale)[:, None])               # dual coefficients
        e_tr = np.sqrt(np.mean((K @ A - Y_tr) ** 2)) / sigma
        e_va = np.sqrt(np.mean((Kva @ A - Y_va) ** 2)) / sigma
        if best is None or e_va < best[1]:
            best = (e_tr, e_va, l)
    return {"gen_train_nrmse": float(best[0]), "gen_val_nrmse": float(best[1]),
            "gen_gap_ratio": float(best[1] / best[0]) if best[0] > 0 else np.nan, "gen_lambda": float(best[2])}


def run_stage_c(exp, store, log=print):
    from QRC.unitary import DEFAULT_LAYERS, generate_alpha
    from QRC.fast_sim import make_state_fn
    cfg = exp.cfg
    C = cfg["stages"]["C"]
    out_dir = exp.dir / "circuits"
    out_dir.mkdir(exist_ok=True)
    rows = []
    for L in C["latent_dims"]:
        lat = store.latent(L)
        Z = lat.scaled("val").reshape(-1, L)
        idx = np.linspace(0, Z.shape[0] - 1, C["n_inputs"]).round().astype(int)
        U = Z[idx]
        # generalisation probe: (z_t, z_t+1) pairs from training and validation trajectories
        def pairs(split, n):
            S = lat.scaled(split)
            ii = np.linspace(0, S.shape[0] * (S.shape[1] - 1) - 1, n).round().astype(int)
            tr, t = ii // (S.shape[1] - 1), ii % (S.shape[1] - 1)
            return S[tr, t], S[tr, t + 1]
        G_tr, G_va = pairs("train", C["gen_samples"]), pairs("val", C["gen_samples"])
        U_f = U[np.linspace(0, len(U) - 1, C["fisher_inputs"]).round().astype(int)]
        for q in C["qubits"]:
            for c in C["circuits"]:
                layers = DEFAULT_LAYERS.get(c, 5)
                fn = efn = jfn = None
                for s in C["seeds"]:
                    p = out_dir / f"C_L{L}_c{c}_q{q}_s{s}.json"
                    if p.exists():
                        rows.append(json.loads(p.read_text()))
                        continue
                    if fn is None:
                        sf = make_state_fn(q, c, layers)
                        fn = jax.jit(jax.vmap(sf, in_axes=(None, 0)))
                        efn = jax.jit(jax.vmap(sf, in_axes=(0, None)))
                        jfn = jax.jit(lambda a, u, sf=sf: (sf(a, u), jax.jacfwd(sf, argnums=1)(a, u)))
                    t0 = time.perf_counter()
                    aseed = alpha_seed(cfg, c, q, s)
                    gen = lambda seed: generate_alpha(c, q, layers, L, seed, cfg["model"]["alpha_range"])
                    alpha = gen(aseed)                       # the stage-A / D reservoir of this seed
                    a_d = jnp.asarray(alpha)
                    states = np.asarray(fn(a_d, jnp.asarray(U)))
                    # expressibility: random parameter draws (same distribution as alpha) for a few
                    # fixed inputs, seeded by the replicate
                    rng = np.random.default_rng([aseed, 7])
                    n_a, n_u = C["expr_alphas"], C["expr_inputs"]
                    A = jnp.asarray(np.stack([gen(int(x)) for x in rng.integers(0, 2**31, n_a)]))
                    E = np.stack([np.asarray(efn(A, jnp.asarray(U[i])))
                                  for i in np.linspace(0, len(U) - 1, n_u).round().astype(int)])
                    del A
                    row = {"L": L, "circuit": c, "q": q, "seed": s, "alpha_seed": aseed, "layers": layers,
                           "n_inputs": len(U), **analyse(states, U, q, C["fidelity_bins"], E)}
                    del E, states
                    row.update(fisher_information(jfn, a_d, U_f))
                    probs = lambda X: np.concatenate([np.abs(np.asarray(fn(a_d, jnp.asarray(X[i:i + 250])))) ** 2
                                                      for i in range(0, len(X), 250)])
                    row.update(generalisation_probe(probs(G_tr[0]), G_tr[1], probs(G_va[0]), G_va[1], lat.sigma_latent))
                    row["time"] = time.perf_counter() - t0
                    tmp = Path(str(p) + f".tmp{os.getpid()}")
                    tmp.write_text(json.dumps(row, indent=1))
                    os.replace(tmp, p)
                    rows.append(row)
                    log(f"C L={L} c={c} q={q} s={s}: feature cos var {row['feat_cos_var']:.3g}, PR "
                        f"{row['feat_pr_centred']:.1f}, expr KL {row['expr_kl']:.3f}, MW {row['meyer_wallach']:.3f}, "
                        f"QFI {row['qfi_mean']:.3g}, CFI/QFI {row['cfi_over_qfi']:.2f}, one-step val "
                        f"{row['gen_val_nrmse']:.4f} (gap x{row['gen_gap_ratio']:.2f}) ({row['time']:.1f}s)")
    import pandas as pd
    (exp.dir / "summary").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(exp.dir / "summary" / "stage_C.csv", index=False)
    return rows
