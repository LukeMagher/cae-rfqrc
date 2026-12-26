"""Results figures of the paper (code identifiers fig04-fig14) and Tables S2 and S3 of its Supplemental Material, from
stored data only.

    python analysis/make_figures.py                       # everything
    python analysis/make_figures.py latent factorial ...  # a subset

Outputs: figures/fig04_recon_field.pdf ... figures/fig14_sampling.pdf and figures/NUMBERS.md (the numbers shown in or
quoted with each figure, and Tables S2 and S3). Nothing is trained or decoded here: the script needs NumPy, SciPy,
pandas, Matplotlib and PyYAML, analysis/common.py, analysis/horizon_cap.py and the modules config, gated, references,
lyapunov and metrics of pipeline/.
Style (analysis/common.py, style()): Computer Modern for text and mathematics, font sizes 8 / 7 / 6.5 pt, every figure
7.0 in wide (two-column width; fig14, a single panel, 3.4 in = one column) without a tight bounding box, bold panel
tags, one colour per latent dimension.
Capped VPTs (Fig. 9, Fig. 13 numbers, Fig. 14) use the common clock of analysis/horizon_cap.py: the VPT and the numerical horizon are both counted from the first prediction.
Inputs (data root, see analysis/common.py):
    cache (paper config)               meta.json, ks_les*.npz, window_horizons_test.npz,
                                       latent*/lt_reference_v2.npz
    experiments/paper_v2               tasks/*/result.json, summary/stage_A_val.csv, summary/gated/readouts.csv
    experiments/scale_leak             (through analysis/input_scale_table.csv)
    analysis/                          field_window.npz, cae_recon.json, latent_les/, feature_spectrum.npz,
                                       topk_directions/,
                                       input_scale_table.csv, l12_ridge_q12_s0.json, longterm_stats.npz,
                                       forecast_best.npz, shot_noise_vpt_capped.json (analysis/shot_noise_summary.py)
"""
import csv
import json
import sys
from functools import lru_cache

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import common  # noqa: E402
from common import (C, COL_W, DARK, EXP, FIG, FS_SMALL, GREY, OUT, QUANTUM, TXT_W, boot_mean, cache_dir,  # noqa: E402
                    kaplan_yorke, rows, selected, style)
from horizon_cap import cap_common  # noqa: E402

LDIMS = [6, 8, 10, 12, 20]
LCOL = {6: C[6], 8: C[1], 10: C[0], 12: C[2], 20: C[3]}        # one colour per latent dimension, in every figure
LMRK = {6: "v", 8: "o", 10: "s", 12: "D", 20: "^"}
QCOL = {8: "#9ec5f4", 10: "#5598e7", 12: "#256abf", 13: "#0d366b"}   # number of qubits: shades of blue (Figs. 7, 12b)
QMRK = {10: "o", 12: "s", 13: "D"}
BAND = "#e4e3df"                                               # reference ranges and finite-time errors
LT_STATS = ["lt2_w1_u", "lt2_spectrum_err", "lt2_hellinger_joint"]
NLAT = r"$N_{\rm lat}$"


def nlat(L):
    return fr"$N_{{\rm lat}}={L}$"


def lt_names():
    """Tick labels of the three long-term statistics."""
    return ["PDF of $u$", f"spectrum,\nmodes 1{common.dash()}8", "joint PDF,\n$(u_x,u_{xx})$"]


def save(fig, name, **kw):
    FIG.mkdir(parents=True, exist_ok=True)
    # the PDFs carry no optional metadata (creation date, creator, producer)
    fig.savefig(FIG / f"{name}.pdf", metadata={"CreationDate": None, "Creator": None, "Producer": None}, **kw)
    plt.close(fig)
    print("wrote", FIG / f"{name}.pdf")


def tag(ax, letter, title=""):
    """Panel tag in bold, e.g. (a), and an optional short title, left-aligned above the axes (same in every figure)."""
    ax.set_title(common.bf(f"({letter})") + (" " + title if title else ""), loc="left")


def note(ax, x, y, s, **kw):
    """Small annotation in axes coordinates."""
    kw = {"transform": ax.transAxes, "fontsize": FS_SMALL, "ha": "left", "va": "top", **kw}
    return ax.text(x, y, s, **kw)


def heat(ax, M, rows_, cols_, fmt, vmax, cmap="Greys", white_above=0.62):
    """Annotated heat map: every cell shows its value."""
    M = np.asarray(M, float)
    ax.imshow(M, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cols_)), cols_)
    ax.set_yticks(range(len(rows_)), rows_)
    ax.grid(False)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, fmt(M[i, j]), ha="center", va="center", fontsize=common.FS_TICK,
                    color="white" if M[i, j] / vmax > white_above else "k")


def ks_spectrum(fixed_mean=True):
    """KS Lyapunov spectrum (cache), its Kaplan-Yorke dimension and 95% batch-means half-widths (10 batches)."""
    z = np.load(cache_dir() / ("ks_les_fixed_mean.npz" if fixed_mean else "ks_les.npz"))
    le, logs, T = z["les"], z["logs"], float(z["T"])
    ci = 1.96 * np.std([x.sum(0) / (len(x) * T) for x in np.array_split(logs, 10)], axis=0, ddof=1) / np.sqrt(10)
    return {"les": le, "ky": kaplan_yorke(le), "ci": ci, "logs": logs, "T": T}


def latent_les(L):
    return json.loads((OUT / "latent_les" / f"L{L}_X_T20_eps1e-06.json").read_text())


def floors(L):
    """Reference errors of the long-term statistics of one latent dimension: `<metric>_floor` / `_floor_max` (finite-time
    error: mean / largest of six groups) and `<metric>_cae` (autoencoder error)."""
    f = next(cache_dir().glob(f"latent{L}_*/lt_reference_v2.npz"))
    return np.load(f, allow_pickle=True)["floors"].item()


# ------------------------------------------------------------------------------------------------ Fig. 4
def field(lines):
    """True and decoded field on the first test window (field_window.npz): true u, decoded field with the mean
    imposed, error of the decoded field, error with the mean imposed (NRMSE of this window written in the two error
    panels)."""
    z = np.load(OUT / "field_window.npz")
    L, n_lt, n_lyap, frame_mean, sigma_u = int(z["L"]), float(z["n_lt"]), int(z["n_lyap"]), float(z["frame_mean"]), \
        float(z["sigma_u"])
    U, Ud = z["u"].astype(np.float64), z["u_decoded"].astype(np.float64)
    Uf = Ud - Ud.mean(1, keepdims=True) + frame_mean
    t = np.arange(len(U)) / n_lyap
    x = np.linspace(0, float(z["domain"]), U.shape[1], endpoint=False)
    vmax = np.abs(U).max()
    emax = 0.5
    rr = np.sqrt(np.mean((Ud - U) ** 2)) / sigma_u
    rf = np.sqrt(np.mean((Uf - U) ** 2)) / sigma_u
    fig, axs = plt.subplots(1, 4, figsize=(TXT_W, 2.1), sharey=True)
    panels = [(U, "a", "true field, $u$", vmax, "RdBu_r"), (Uf, "b", "decoded, mean imposed", vmax, "RdBu_r"),
              (Ud - U, "c", "error, decoded field", emax, "PuOr_r"), (Uf - U, "d", "error, mean imposed", emax, "PuOr_r")]
    ims = []
    for ax, (F, letter, title, vm, cm) in zip(axs, panels):
        ims.append(ax.pcolormesh(x, t, F, cmap=cm, vmin=-vm, vmax=vm, shading="auto", rasterized=True))
        tag(ax, letter, title)
        ax.set_xlabel("$x$")
        ax.grid(False)
    fig.colorbar(ims[1], ax=axs[:2], fraction=0.045, pad=0.02, aspect=28)
    fig.colorbar(ims[3], ax=axs[2:], fraction=0.045, pad=0.02, aspect=28)
    for ax, e in ((axs[2], rr), (axs[3], rf)):
        note(ax, 0.96, 0.965, f"NRMSE {100 * e:.1f}" + common.pct(), ha="right",
             bbox=dict(fc="white", ec="none", pad=1.5))
    axs[0].set_ylabel("$t$ (LT)")
    save(fig, "fig04_recon_field", dpi=300)
    lines += [f"## Fig. 4: L{L}, test window 0 (traj {int(z['traj'])}), {n_lt:g} LT", "",
              f"NRMSE raw {rr:.4f}, mean imposed {rf:.4f}; decoded mean offset {np.mean(Ud.mean(1)) - frame_mean:+.4f}; "
              f"max |u| {vmax:.2f}", ""]


# ------------------------------------------------------------------------------------------------ Fig. 5
def latent(lines):
    """(a) reconstruction error of the autoencoders (cae_recon.json), in per cent of sigma_u; (b) Lyapunov spectra of
    the latent dynamics (latent_les/) against the spectrum of the KS equation with fixed mean, and their differences
    with the 95% half-widths of both estimates; (c) relative errors of the leading exponent and of the Kaplan-Yorke
    dimension. Panels (b) and (c) show the exponents of Table S2 of the Supplemental Material."""
    ks = ks_spectrum()
    FM, kci, ky_ref = ks["les"], ks["ci"], ks["ky"]
    rec = pd.DataFrame(json.loads((OUT / "cae_recon.json").read_text()))
    assert list(rec.L) == LDIMS
    fig = plt.figure(figsize=(TXT_W, 3.0))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.75, 1.1], height_ratios=[1.75, 1.0])
    a, b, c = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[:, 2])
    b2 = fig.add_subplot(gs[1, 1], sharex=b)
    x = np.arange(len(rec))
    for i in x:
        a.plot([i, i], [100 * rec.nrmse_meanfix[i], 100 * rec.nrmse_raw[i]], color=GREY, lw=0.8, zorder=0)
    a.plot(x, 100 * rec.nrmse_raw, "o", mfc="white", color=GREY, label="decoded field")
    a.plot(x, 100 * rec.nrmse_meanfix, "o", color=DARK, label="decoded field with\nthe mean imposed")
    a.set_xticks(x, [f"{l}" for l in rec.L])
    a.set_xlabel(f"latent dimension, {NLAT}")
    a.set_ylabel(f"reconstruction error ({common.pct()})")
    a.set_ylim(0, 11.5)
    a.set_yticks([0, 2, 4, 6, 8, 10])
    a.legend(loc="upper left")
    tag(a, "a")

    k = np.arange(1, 9)
    off = {6: -0.26, 8: -0.13, 10: 0.0, 12: 0.13, 20: 0.26}
    b.axhline(0, color=GREY, lw=0.5)
    b.plot(k, FM[:8], "-", color="k", lw=0.7, zorder=1)
    b.hlines(FM[:8], k - 0.38, k + 0.38, color="k", lw=1.3, zorder=1)
    b2.axhline(0, color="k", lw=1.0, zorder=1)
    for i in range(8):
        b2.fill_between([k[i] - 0.38, k[i] + 0.38], -kci[i], kci[i], color=BAND, lw=0, zorder=0)
    hs = [Line2D([], [], color="k", lw=1.3, label="KS equation,\nfixed mean")]
    new = ["## Fig. 5b, 5c: latent Lyapunov spectra against the fixed-mean KS spectrum", "",
           f"KS fixed mean: les {np.round(FM[:8], 5).tolist()}; 95% half-widths {np.round(kci[:8], 5).tolist()}; "
           f"KY {ky_ref:.4f}", "",
           "| L | difference from KS, l1..l8 | 95% half-widths (latent), l1..l8 | l1 rel. error (%) | "
           "l1 95% half-width / KS l1 (%) | KY | KY rel. error (%) |", "|---|---|---|---|---|---|---|"]
    e1, ek = [], []
    for L in LDIMS:
        d = latent_les(L)
        le, ci = np.array(d["les"][:8]), np.array(d["ci95"][:8])
        n = len(le)
        b.errorbar(k[:n] + off[L], le, yerr=ci, fmt=LMRK[L], color=LCOL[L], ms=3.2, lw=0.8, capsize=0, zorder=3)
        b2.errorbar(k[:n] + off[L], le - FM[:n], yerr=ci, fmt=LMRK[L], color=LCOL[L], ms=3.2, lw=0.8, capsize=0,
                    zorder=3)
        hs.append(Line2D([], [], color=LCOL[L], marker=LMRK[L], ms=3.2, ls="none", label=nlat(L)))
        e1.append(100 * (le[0] / FM[0] - 1))
        ek.append(100 * (d["ky"] / ky_ref - 1))
        new.append(f"| {L} | {np.round(le - FM[:n], 4).tolist()} | {np.round(ci, 4).tolist()} | {e1[-1]:+.2f} | "
                   f"{100 * ci[0] / FM[0]:.1f} | {d['ky']:.4f} | {ek[-1]:+.2f} |")
    new += ["", f"largest |l1 rel. error| {max(np.abs(e1)):.1f}%; largest |KY rel. error| {max(np.abs(ek)):.1f}% "
            f"(L6), {max(np.abs(ek[1:])):.2f}% for L >= 8; KS l1 95% half-width {100 * kci[0] / FM[0]:.1f}% of l1", ""]
    b.set_ylabel(r"Lyapunov exponent, $\lambda_i$")
    b.set_xlim(0.45, 8.55)
    b.set_ylim(-0.36, 0.08)
    b.tick_params(labelbottom=False)
    b.legend(handles=hs, loc="lower left")
    tag(b, "b")
    b2.set_xticks(k)
    b2.set_xlabel("index of the exponent, $i$")
    b2.set_ylabel(r"$\lambda_i-\lambda_i^{\rm KS}$")
    b2.set_ylim(-0.045, 0.055)
    b2.set_yticks([-0.04, 0, 0.04])

    w = 0.38
    e1, ek = np.abs(e1), np.abs(ek)
    c.bar(x - w / 2, e1, w, color=DARK, lw=0, label=r"exponent $\lambda_1$")
    c.bar(x + w / 2, ek, w, color="white", edgecolor=DARK, lw=0.7, label=r"dimension $D_{\rm KY}$")
    for xi, v in list(zip(x - w / 2, e1)) + list(zip(x + w / 2, ek)):
        c.text(xi, v + 0.08, f"{v:.1f}", ha="center", va="bottom", fontsize=FS_SMALL)
    c.set_xticks(x, [f"{l}" for l in LDIMS])
    c.set_xlabel(f"latent dimension, {NLAT}")
    c.set_ylabel(f"error relative to the KS equation ({common.pct()})")
    c.set_ylim(0, 5.6)
    c.grid(axis="x", visible=False)
    c.legend(loc="upper right")
    tag(c, "c")
    save(fig, "fig05_latent_space")
    lines += ["## Fig. 5a: CAE reconstruction on the test split (every 25th frame)", "",
              "| L | NRMSE raw | offset / sigma_u | NRMSE mean imposed |", "|---|---|---|---|"]
    sig = json.loads((cache_dir() / "meta.json").read_text())["sigma_u"]
    lines += [f"| {r.L} | {r.nrmse_raw:.4f} | {abs(r.mean_offset) / sig:.4f} | {r.nrmse_meanfix:.4f} |"
              for r in rec.itertuples()]
    lines.append("")
    lines += new


# ------------------------------------------------------------------------------------------------ Fig. 6
@lru_cache(None)
def _variance():
    """Balanced decomposition of the variance of the test VPT (readout x 72 windows) over numerical test A, circuits
    C11, C13 and C14 (1620 readouts), with the routine of pipeline/gated.py; and the mean VPT by leak rate."""
    from pipeline import gated
    df = pd.read_csv(EXP / "paper_v2/summary/gated/readouts.csv")
    A = df[(df.stage == "A") & df.circuit.isin(QUANTUM)].reset_index(drop=True)
    return A, gated.variance_decomposition(A), A.groupby("leak").test_vpt_latent_mean.mean()


def factorial(lines):
    """Hyperparameter study (numerical test A; C11, C13, C14): (a) test VPT of the selected readouts against the
    number of qubits (mean and 95% bootstrap interval), (b) the same means as an annotated map (every latent
    dimension and number of qubits; see the VPT column of tables()), (c) validation VPT against the Tikhonov
    parameter, (d) percentage of stable closed loops against the leak rate, (e) shares of the variance of the test
    VPT."""
    s = selected("paper_v2", stage="A", circuit=QUANTUM)
    fig = plt.figure(figsize=(TXT_W, 4.35))
    gs = fig.add_gridspec(2, 1)
    top, bot = gs[0].subgridspec(1, 2, width_ratios=[1, 1.05]), gs[1].subgridspec(1, 3, width_ratios=[1, 1, 1.15])
    a, b = fig.add_subplot(top[0]), fig.add_subplot(top[1])
    c, d, e = fig.add_subplot(bot[0]), fig.add_subplot(bot[1]), fig.add_subplot(bot[2])
    lines += ["## Fig. 6a: test VPT of the validation-selected readouts (mean, 95% bootstrap interval)", ""]
    qs, M = [6, 8, 10, 11, 12, 13], []
    for L in LDIMS:
        t = []
        for q, g in s[s.L == L].groupby("q"):
            t.append((q, *boot_mean(g)))
        t = np.array(t)
        assert [int(v) for v in t[:, 0]] == qs
        M.append(t[:, 1])
        a.fill_between(t[:, 0], t[:, 2], t[:, 3], color=LCOL[L], alpha=0.18, lw=0)
        a.plot(t[:, 0], t[:, 1], marker=LMRK[L], color=LCOL[L], label=nlat(L))
        lines.append(f"L{L}: " + ", ".join(f"q{int(r[0])} {r[1]:.2f} ({r[2]:.2f}-{r[3]:.2f})" for r in t))
    lines.append("")
    a.set_xlabel("number of qubits, $n$ (activations, $2^n$)")
    a.set_ylabel("test VPT (LT)")
    a.set_xticks(qs)
    a.legend(loc="upper left")
    tag(a, "a")

    M = np.array(M)
    heat(b, M, [f"{L}" for L in LDIMS], [f"{q}" for q in qs], lambda v: f"{v:.2f}", vmax=6.5)
    b.set_xlabel("number of qubits, $n$")
    b.set_ylabel(f"latent dimension, {NLAT}")
    tag(b, "b", "mean test VPT (LT)")
    # the map shows the means of panel (a); at n = 12 and 13 they are the VPT column of the second table of tables(),
    # which averages the stored per-readout means (difference below 1e-5 LT: rounding of the stored values)
    for i, L in enumerate(LDIMS):
        for j in (4, 5):
            tab = s[(s.L == L) & (s.q == qs[j])].test_vpt_latent_mean.mean()
            assert abs(M[i, j] - tab) < 1e-5 and f"{M[i, j]:.2f}" == f"{tab:.2f}"

    v = pd.read_csv(EXP / "paper_v2/summary/stage_A_val.csv")
    v = v[(v.stage == "A") & v.circuit.isin(QUANTUM)]
    bl = s.set_index(["L", "circuit", "q", "seed"]).leak
    v = v[[bl.get((r.L, r.circuit, r.q, r.seed)) == r.leak for r in v.itertuples()]]
    for L, q in ((8, 13), (10, 13), (12, 12), (20, 12)):
        g = v[(v.L == L) & (v.q == q)].groupby("lambda").val_vpt_mean.mean()
        c.plot(g.index, g.values, marker=LMRK[L], color=LCOL[L], ms=3, label=f"{nlat(L)}, $n={q}$")
    c.set_xscale("log")
    c.set_xticks([1e-13, 1e-10, 1e-7, 1e-4, 1e-1])
    c.minorticks_off()
    c.set_xlabel(r"Tikhonov parameter, $\beta_0$")
    c.set_ylabel("validation VPT (LT)")
    c.set_ylim(0, 7.3)
    c.set_yticks(range(0, 7))
    c.legend(loc="upper right", handlelength=1.3)
    tag(c, "c")

    a_ = rows("paper_v2")
    a_ = a_[(a_.stage == "A") & a_.circuit.isin(QUANTUM) & (a_.q >= 10)]
    for L in LDIMS:
        g = a_[a_.L == L].groupby("leak").G_stable.mean()
        # N_lat = 8 and 10 coincide at 100%: N_lat = 8 is drawn first, with larger markers and a wider line
        d.plot(g.index, 100 * g.values, marker=LMRK[L], color=LCOL[L], ms=5 if L == 8 else 3,
               lw=2.4 if L == 8 else 1.4, zorder=2 if L == 8 else 3, label=nlat(L))
    d.set_xscale("log")
    d.set_xticks([0.1, 0.2, 0.3, 0.5, 0.7, 1.0], ["0.1", "0.2", "0.3", "0.5", "0.7", "1"])
    d.minorticks_off()
    d.set_xlabel(r"leak rate, $\varepsilon$")
    d.set_ylabel(f"readouts that satisfy the\nstability criterion ({common.pct()})")
    d.set_ylim(-3, 105)
    tag(d, "d")

    _, vd, _ = _variance()
    eta = dict(zip(vd.term, 100 * vd.eta2))
    named = [("number of qubits, $n$", "q"), (f"latent dimension, {NLAT}", "L"), (fr"$n\times${NLAT}", "L x q"),
             ("test window", "window"), (fr"{NLAT}$\,\times\,$test window", "L x window"),
             (fr"{NLAT}$\,\times\,\varepsilon$", "L x leak"), (r"leak rate, $\varepsilon$", "leak"),
             ("fixed circuit", "circuit"), ("seed", "seed")]
    rest = sum(val for key, val in eta.items() if key not in [k for _, k in named])
    labs = [n for n, _ in named] + ["remaining interactions"]
    vals = [eta[k] for _, k in named] + [rest]
    y = np.arange(len(vals))[::-1]
    e.barh(y, vals, 0.68, color=[DARK] * len(named) + [GREY], lw=0)
    for yi, val in zip(y, vals):
        e.text(val + 0.8, yi, f"{val:.1f}" if val >= 0.05 else "$<0.01$", ha="left", va="center", fontsize=FS_SMALL)
    assert max(eta["circuit"], eta["seed"]) < 0.01
    e.set_yticks(y, labs, fontsize=FS_SMALL)
    e.set_xlim(0, 46)
    e.set_xlabel(f"share of the variance ({common.pct()})")
    e.grid(axis="y", visible=False)
    e.tick_params(axis="y", length=0)
    tag(e, "e")
    save(fig, "fig06_factorial")
    lines += ["## Fig. 6e: shares of the variance of the test VPT shown as bars (terms as in the "
              "variance decomposition below)", "",
              "; ".join(f"{k} {eta[k]:.1f}%" for _, k in named) + f"; remaining interactions {rest:.1f}% "
              "(L x circuit, circuit x q, circuit x leak, q x leak and the residual)", ""]


def variance(lines):
    """Variance decomposition of the test VPT and the effect of the leak rate on the mean VPT (numbers only)."""
    A, v, m = _variance()
    lines += [f"## Experiment A variance decomposition, C11/C13/C14 (n readouts {len(A)})", ""]
    lines += [f"{t}: {100 * e:.3f}%" for t, e in zip(v.term, v.eta2)]
    lines += [f"mean VPT by leak {m.round(3).to_dict()}; range {m.max() - m.min():.3f} LT", ""]


# ------------------------------------------------------------------------------------------------ Fig. 7
def mechanism(lines):
    """(a) eigenvalues of the centred covariance of the activations (feature_spectrum.npz, paper data); (b) validation
    VPT of readouts restricted to the K leading eigendirections of R R^T (topk_directions/, fine-dt data; 10 latent
    dimensions, seed 0, leak rate 0.1). Value labels: n = 12 at K = 1000 and with all directions, n = 10 with all."""
    fs = np.load(OUT / "feature_spectrum.npz")
    fig, (a, b) = plt.subplots(1, 2, figsize=(TXT_W, 2.45))
    sty = {"c14_q10": (QCOL[10], "o", "-", "C14, $n=10$ (1024)"), "c14_q12": (QCOL[12], "s", "-", "C14, $n=12$ (4096)"),
           "leg5": (GREY, "^", "--", r"Legendre, degree $\leq5$ (3003)")}
    for k, (col, _, ls, lab) in sty.items():
        ev = np.sort(fs[k])[::-1]
        ev = ev / ev[0]
        ev = ev[ev > 1e-15]
        a.loglog(np.arange(1, len(ev) + 1), ev, color=col, lw=1.1 if k == "c14_q10" else 1.7, ls=ls,
                 zorder=3 if k == "c14_q10" else 2, label=f"{lab}: {float(fs['pr_' + k]):.1f}")
    a.set_xlabel("index of the eigenvalue, $i$")
    a.set_ylabel(r"eigenvalue relative to the largest, $\mu_i/\mu_1$")
    tag(a, "a", f"spectrum of the activations, {nlat(10)}")
    a.legend(loc="lower left", title="activations (number): participation ratio", alignment="left")
    lines += ["## Fig. 7b: readout on the top-k eigendirections (validation VPT)", ""]
    for n, key in {"c140q10": "c14_q10", "c140q12": "c14_q12", "leg5": "leg5"}.items():
        col, mk, ls, lab = sty[key]
        z = np.load(OUT / "topk_directions" / f"topk_spec_{n}.npz")
        ks = z["ks"]
        v = np.array([z["val"][i, z["sel"][i]].mean() for i in range(len(ks))])
        b.semilogx(ks, v, marker=mk, ls=ls, color=col, ms=3.5, label=lab)
        mu = np.sort(z["mu"])[::-1] / np.sort(z["mu"])[::-1][0]
        lines.append(f"{n}: " + ", ".join(f"k {k}: VPT {x:.2f} (mu_k/mu_1 {mu[k - 1]:.1e})" for k, x in zip(ks, v)))
        if key == "c14_q10":
            b.annotate(f"{v[-1]:.2f}", (ks[-1], v[-1]), xytext=(4, -7), textcoords="offset points",
                       fontsize=FS_SMALL, color=col)
        if key == "c14_q12":
            i = list(ks).index(1000)
            b.annotate(f"{v[i]:.2f}", (ks[i], v[i]), xytext=(-18, 3), textcoords="offset points",
                       fontsize=FS_SMALL, color=col)
            b.annotate(f"{v[-1]:.2f}", (ks[-1], v[-1]), xytext=(-18, 2), textcoords="offset points",
                       fontsize=FS_SMALL, color=col)
    b.set_xlabel("number of leading eigendirections, $K$")
    b.set_ylabel("validation VPT (LT)")
    tag(b, "b", "readout on the leading eigendirections")
    b.legend(loc="upper left")
    save(fig, "fig07_mechanism")
    lines.append("")


# ------------------------------------------------------------------------------------------------ Fig. 8
def bandwidth(lines):
    """Input scaling s (numerical test S): (a) test VPT against s, (b) participation ratio of the centred leaky
    reservoir states (input_scale_table.csv), (c) 12 latent dimensions, 12 qubits, seed 0, leak rate 1: validation VPT
    against the Tikhonov parameter. Crosses mark failures of the separate 2000-step boundedness check in
    l12_ridge_stability.py (l12_ridge_q12_s0.json)."""
    rows_ = list(csv.DictReader(open(OUT / "input_scale_table.csv")))
    sel = {(10, 10): ":", (10, 12): "--", (10, 13): "-", (12, 12): "--", (12, 13): "-"}
    fig, axs = plt.subplots(1, 3, figsize=(TXT_W, 2.45))
    lines += ["## Fig. 8: input scale", ""]
    for (L, q), ls in sel.items():
        r = sorted([x for x in rows_ if int(x["L"]) == L and int(x["q"]) == q], key=lambda x: float(x["s"]))
        s = [float(x["s"]) for x in r]
        for ax, key in ((axs[0], "vpt"), (axs[1], "pr")):
            ax.plot(s, [float(x[key]) for x in r], marker=QMRK[q], ls=ls, color=LCOL[L], ms=3.2, lw=1.1,
                    label=f"{nlat(L)}, $n={q}$")
        lines.append(f"L{L} q{q}: " + ", ".join(f"s {x['s']}: VPT {float(x['vpt']):.2f} PR {float(x['pr']):.1f} "
                                                f"log10lam {float(x['lam']):.1f}" for x in r))
    for ax in axs[:2]:
        ax.set_xscale("log")
        ax.set_xticks([0.25, 0.5, 1, 1.5, 2.5], ["0.25", "0.5", "1", "1.5", "2.5"])
        ax.minorticks_off()
        ax.set_xlabel("input scaling, $s$ (angles in $[0,s]$)")
    axs[0].set_ylabel("test VPT (LT)")
    tag(axs[0], "a", "forecast")
    axs[1].legend(loc="upper left")
    axs[1].set_ylabel("participation ratio")
    tag(axs[1], "b", "reservoir states")
    d = json.loads((OUT / "l12_ridge_q12_s0.json").read_text())
    cols = {0.5: "#93d6b9", 1.0: "#4fc096", 1.5: "#178f64", 2.5: "#0a4d36"}      # input scaling: shades of green
    ax = axs[2]
    for s, col in cols.items():
        r = sorted([v for v in d.values() if v["s"] == s and v["leak"] == 1.0], key=lambda v: v["lam"])
        lam = np.array([v["lam"] for v in r])
        vp = np.array([v["val_vpt"] for v in r])
        ok = np.array([bool(v["bounded"]) and v["out_frac"] < 0.01 for v in r])
        ax.semilogx(lam, vp, "-", color=col, lw=1.1)
        ax.semilogx(lam[ok], vp[ok], "o", color=col, ms=3.2)
        ax.semilogx(lam[~ok], vp[~ok], "x", color=col, ms=4.5, mew=1.2)
        lines.append(f"L12 q12 seed 0 leak 1, s {s}: " + ", ".join(f"lam {l:.0e}: VPT {x:.2f} "
                                                                  f"{'on' if o else 'OFF'}" for l, x, o in zip(lam, vp, ok)))
    hs = [Line2D([], [], color=col, marker="o", ms=3.2, lw=1.1, label=f"$s={s:g}$") for s, col in cols.items()]
    hs.append(Line2D([], [], color=DARK, marker="x", ms=4.5, mew=1.2, ls="none", label="not bounded"))
    ax.set_xticks([1e-13, 1e-11, 1e-9, 1e-7, 1e-5, 1e-3])
    ax.minorticks_off()
    ax.set_xlabel(r"Tikhonov parameter, $\beta_0$")
    ax.set_ylabel("validation VPT (LT)")
    tag(ax, "c", f"{nlat(12)}, $n=12$, $\\varepsilon=1$")
    ax.set_ylim(0, 3.4)
    ax.legend(handles=hs, loc="center left", bbox_to_anchor=(0.0, 0.635), handlelength=1.4)
    save(fig, "fig08_bandwidth")
    lines.append("")


# ------------------------------------------------------------------------------------------------ Fig. 9
def training(lines):
    """Numerical test B: 4 configurations x 5 seeds x 6 nested training lengths. Every test forecast is scored only up
    to its window's truth horizon (window_horizons_test.npz, 'discretisation'): VPT_valid = min(VPT, horizon), both
    counted from the first prediction (analysis/horizon_cap.py, cap_common).
    (a) valid test VPT, (b) validation one-step error, (c) selected Tikhonov parameter."""
    h = np.load(cache_dir() / "window_horizons_test.npz")["discretisation"]
    d = rows("paper_v2")
    b = d[d.stage == "B"].copy()
    b["cap"] = [cap_common(w, h)[0].mean() for w in b.win]
    b["raw"] = [np.mean(w) for w in b.win]
    b["exc"] = [cap_common(w, h)[1].mean() for w in b.win]
    cfg = {(8, 130, 0.1): ("o", "-", f"{nlat(8)}, C13, $\\varepsilon=0.1$"),
           (8, 130, 0.2): ("s", "--", f"{nlat(8)}, C13, $\\varepsilon=0.2$"),
           (10, 110, 0.1): ("D", "--", f"{nlat(10)}, C11, $\\varepsilon=0.1$"),
           (10, 140, 0.1): ("^", "-", f"{nlat(10)}, C14, $\\varepsilon=0.1$")}
    fig, axs = plt.subplots(1, 3, figsize=(TXT_W, 2.55))
    lines += ["## Fig. 9: experiment B (q13, 5 seeds; VPT scored up to each window's truth horizon)", "",
              "| config | train LT | valid VPT | raw VPT | forecasts reaching horizon | one-step (median) | median log10 lam | "
              "stable | stats | dyn | PASS |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, (m, ls, lab) in cfg.items():
        col = LCOL[key[0]]
        s = b[(b.L == key[0]) & (b.circuit == key[1]) & (b.leak == key[2])]
        t = s.groupby("train_lt").agg(cap=("cap", "mean"), lo=("cap", "min"), hi=("cap", "max"), raw=("raw", "mean"),
                                      exc=("exc", "mean"), os=("val_onestep", "median"),
                                      lam=("lambda", lambda x: np.median(np.log10(x))),
                                      st=("G_stable", "mean"), sa=("G_stats", "mean"), dy=("G_dyn", "mean"),
                                      ps=("PASS", "mean"))
        T = t.index.values
        axs[0].plot(T, t.cap, marker=m, ls=ls, color=col, ms=3.2, lw=1.1, label=lab)
        axs[0].fill_between(T, t.lo, t.hi, color=col, alpha=0.12, lw=0)
        axs[1].plot(T, t.os, marker=m, ls=ls, color=col, ms=3.2, lw=1.1)
        axs[2].plot(T, 10.0 ** t.lam, marker=m, ls=ls, color=col, ms=3.2, lw=1.1)
        for Ti, r in t.iterrows():
            lines.append(f"| L{key[0]} c{key[1]} eps{key[2]} | {Ti:.0f} | {r.cap:.2f} | {r.raw:.2f} | {r.exc:.3f} | "
                         f"{r.os:.1e} | {r.lam:.0f} | {r.st:.1f} | {r.sa:.1f} | {r.dy:.1f} | {r.ps:.1f} |")
    lines.append("")
    for ax in axs:
        ax.set_xscale("log", base=2)
        ax.set_xticks([250, 500, 1000, 2000, 4000], ["250", "500", "1000", "2000", "4000"])
        ax.minorticks_off()
        ax.set_xlabel("training length (LT)")
    axs[0].set_ylabel("test VPT (LT)")
    tag(axs[0], "a", "forecast")
    axs[1].set_yscale("log")
    axs[1].set_ylabel("validation one-step error")
    tag(axs[1], "b", "one-step error")
    axs[2].set_yscale("log")
    axs[2].set_yticks([1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7])
    axs[2].minorticks_off()
    axs[2].set_ylabel(r"selected $\beta_0$ (median)")
    tag(axs[2], "c", "Tikhonov parameter")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside upper center", ncol=4, handlelength=2.6)
    save(fig, "fig09_training")


# ------------------------------------------------------------------------------------------------ Fig. 10
def longterm(lines):
    """Long-term statistics of the decoded forecasts of the selected readouts of numerical test A (8 latent dimensions:
    C13, 13 qubits; 10 latent dimensions: C14, 13 qubits; leak rate 0.1; seeds 0-2), of the KS equation (test data)
    and of the decoded true latent states (longterm_stats.npz)."""
    z = np.load(OUT / "longterm_stats.npz")
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(TXT_W, 2.6))
    ue = z["u_edges"]
    uc = 0.5 * (ue[1:] + ue[:-1])
    DOT = (0, (1, 1.2))
    # one style per data set in the three panels: (colour, line style, line width, marker, filled)
    sty = {"cae8": (DARK, DOT, 0.9, "o", False), "cae10": (GREY, "--", 1.0, "s", False),
           "qesn8": (LCOL[8], DOT, 1.1, "o", True), "qesn10": (LCOL[10], "--", 1.0, "s", True)}
    lab = {"cae8": f"autoencoder, {nlat(8)}", "cae10": f"autoencoder, {nlat(10)}",
           "qesn8": f"RF-QRC, {nlat(8)}", "qesn10": f"RF-QRC, {nlat(10)}"}
    a.semilogy(uc, z["truth_u"], color="k", lw=1.2)
    for key in ("cae10", "cae8", "qesn10", "qesn8"):
        col, ls, lw, _, _ = sty[key]
        a.semilogy(uc, z[key + "_u"], color=col, lw=lw, ls=ls)
    a.set_ylim(1e-4, 1)
    a.set_xlabel("$u$")
    a.set_ylabel("PDF")
    tag(a, "a", "PDF of $u$")
    k = np.arange(1, 13)
    t = z["truth_spec"][:12]
    b.axhline(1, color="k", lw=0.8)
    b.axvspan(8.5, 12.5, color="#efeeea", lw=0, zorder=0)
    lines += ["## Fig. 10: long-term statistics of the headline readouts", "",
              f"energy share of modes k>8 among k=1..16 (truth): {z['truth_spec'][8:].sum() / z['truth_spec'].sum():.1e}"]
    for L, off in ((8, -0.17), (10, 0.17)):
        mk = sty[f"qesn{L}"][3]
        b.semilogy(k + off, z[f"cae{L}_spec"][:12] / t, mk, mfc="white", color=sty[f"cae{L}"][0], ms=4.2, mew=0.9)
        b.semilogy(k + off, z[f"qesn{L}_spec"][:12] / t, mk, color=LCOL[L], ms=2.3)
        lines.append(f"L{L} spectrum ratio k1..12: QESN {np.round(z[f'qesn{L}_spec'][:12] / t, 2).tolist()}; "
                     f"CAE {np.round(z[f'cae{L}_spec'][:12] / t, 2).tolist()}")
    b.text(10.5, 0.42, "$<10^{-4}$ of\nthe energy", fontsize=FS_SMALL, ha="center", va="center", color=DARK)
    b.set_ylim(0.2, 1000)  # Include both reconstructions and forecasts up to mode 12.
    b.set_xticks([1, 4, 8, 12])
    b.set_xlabel("Fourier mode")
    b.set_ylabel("energy relative to the KS equation")
    tag(b, "b", "energy spectrum")
    jx, jy = z["jx"], z["jy"]
    X, Y = 0.5 * (jx[1:] + jx[:-1]), 0.5 * (jy[1:] + jy[:-1])
    lev = [1e-4, 1e-3, 4e-3, 1.2e-2]
    c.contourf(X, Y, z["truth_j"].T, levels=lev + [1], colors=["#f0efec", "#d6d5d0", "#b0afa9", "#8a8985"])
    c.contour(X, Y, z["truth_j"].T, levels=lev, colors="k", linewidths=0.5)
    for key in ("qesn10", "qesn8", "cae10", "cae8"):
        col, ls, lw, _, _ = sty[key]
        c.contour(X, Y, z[key + "_j"].T, levels=lev, colors=col, linewidths=0.85, linestyles=[ls])
    c.set_xlim(-3.2, 3.9)
    c.set_ylim(-3.5, 3.5)
    c.grid(False)
    c.set_xlabel("$u_x$")
    c.set_ylabel("$u_{xx}$")
    tag(c, "c", "joint distribution of $(u_x,u_{xx})$")   # contours: probability per bin
    hs = [Line2D([], [], color="k", lw=1.2, label="KS equation")]
    for key in ("cae8", "cae10", "qesn8", "qesn10"):
        col, ls, lw, mk, filled = sty[key]
        hs.append(Line2D([], [], color=col, ls=ls, lw=lw, marker=mk, ms=2.6 if filled else 4.0,
                         mfc=col if filled else "white", mew=0.9, label=lab[key]))
    fig.legend(handles=hs, loc="outside upper center", ncol=5, handlelength=2.3, columnspacing=0.9)
    save(fig, "fig10_longterm")
    lines.append("")


# ------------------------------------------------------------------------------------------------ Fig. 11
def floors_fig(lines):
    """Distances of the long-term statistics to those of the KS equation, against the two reference errors (numerical
    test A, validation-selected leak rate, 12 and 13 qubits, C11/C13/C14 x 3 seeds, readouts that satisfy the stability
    criterion). Finite-time error: the same distance for true data of the length of one forecast sample against the
    whole test split (mean and largest of 6 groups). Autoencoder error: decode(encode(test split)) against the test
    split. (c) Number of the 18 selected readouts of each latent dimension that satisfy each criterion."""
    s = selected("paper_v2", stage="A", circuit=QUANTUM)
    Ls = [8, 10, 12, 20]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(TXT_W, 2.75), gridspec_kw={"width_ratios": [1.15, 1.0, 0.8]})
    lines += ["## Fig. 11: long-term statistics vs floors (experiment A, q 12-13, stable selected readouts)", "",
              "| L | n stable/18 | stats (of 18) | dyn (of 18) | all three (of 18) | " +
              " | ".join(f"{m}: samp max / CAE / QESN med / excess med (max)" for m in LT_STATS) + " |",
              "|" + "---|" * (5 + len(LT_STATS))]
    w = 0.19
    rng = np.random.default_rng(0)
    for i, m in enumerate(LT_STATS):
        f0 = floors(10)
        a.add_patch(plt.Rectangle((i - 0.45, 1e-4), 0.9, f0[m + "_floor_max"] - 1e-4, color=BAND, lw=0, zorder=0))
        a.plot([i - 0.45, i + 0.45], [f0[m + "_floor"]] * 2, color=GREY, lw=0.8, ls=":", zorder=1)
        for j, L in enumerate(Ls):
            x = i + (j - 1.5) * w
            g = s[(s.L == L) & (s.q >= 12) & s.G_stable.astype(bool)]
            fl = floors(L)
            a.plot([x - 0.08, x + 0.08], [fl[m + "_cae"]] * 2, color="k", lw=1.4, zorder=3)
            a.scatter(x + rng.uniform(-0.05, 0.05, len(g)), g["d_" + m], s=4, color=LCOL[L], alpha=0.75, lw=0, zorder=2)
    a.set_yscale("log")
    a.set_ylim(5e-4, 0.4)
    a.set_xticks(range(len(LT_STATS)), lt_names())
    a.set_ylabel("distance to the statistics of the KS equation")
    a.grid(axis="x", visible=False)
    tag(a, "a")
    for j, L in enumerate(Ls):
        g = s[(s.L == L) & (s.q >= 12)]
        gs = g[g.G_stable.astype(bool)]
        fl = floors(L)
        cells = []
        for i, m in enumerate(LT_STATS):
            x = (gs["d_" + m] - fl[m + "_cae"]) / fl[m + "_floor_max"]
            b.scatter(i + (j - 1.5) * w + rng.uniform(-0.05, 0.05, len(x)), x, s=4, color=LCOL[L], alpha=0.75, lw=0)
            cells.append(f"{fl[m + '_floor_max']:.4f} / {fl[m + '_cae']:.4f} / {gs['d_' + m].median():.4f} / "
                         f"{x.median():+.2f} ({x.max():.2f})")
        lines.append(f"| {L} | {len(gs)} | {int(g.G_stats.sum())}/{len(g)} | {int(g.G_dyn.sum())}/{len(g)} | "
                     f"{int(g.PASS.sum())}/{len(g)} | "
                     + " | ".join(cells) + " |")
    b.axhline(0, color="k", lw=0.7)
    b.axhline(3, color=C[7], lw=1.0, ls="--")
    b.text(2.45, 3.12, "threshold", color=C[7], fontsize=FS_SMALL, ha="right", va="bottom")
    b.set_xticks(range(len(LT_STATS)), lt_names())
    b.set_ylabel("(distance $-$ autoencoder error)\n/ finite-time error")
    b.grid(axis="x", visible=False)
    b.set_ylim(-2, 5.2)
    tag(b, "b")
    crit = [("G_stable", "stability"), ("G_stats", "statistics"), ("G_dyn", "dynamics"), ("PASS", "all three")]
    N = np.array([[int(s[(s.L == L) & (s.q >= 12)][k].sum()) for k, _ in crit] for L in LDIMS])
    n_sel = [len(s[(s.L == L) & (s.q >= 12)]) for L in LDIMS]
    assert set(n_sel) == {18}
    heat(c, N.T, [n for _, n in crit], [f"{L}" for L in LDIMS], lambda v: f"{int(v)}", vmax=24)
    c.set_xlabel(f"latent dimension, {NLAT}")
    c.set_ylabel("criterion")
    tag(c, "c", "readouts (of 18)")
    hs = [Line2D([], [], color=LCOL[L], marker="o", ms=3, ls="none", label=f"RF-QRC, {nlat(L)}") for L in Ls]
    hs += [Line2D([], [], color="k", lw=1.4, label="autoencoder error"),
           Patch(color=BAND, label="finite-time error")]
    fig.legend(handles=hs, loc="outside upper center", ncol=6, columnspacing=1.0, handletextpad=0.4)
    save(fig, "fig11_floors")
    lines.append("")
    lines += ["## Fig. 11c: number of the 18 selected readouts (q 12-13) that satisfy each criterion",
              "", "| L | stable | stats | dyn | all three |", "|---|---|---|---|---|"]
    lines += [f"| {L} | " + " | ".join(str(v) for v in N[i]) + " |" for i, L in enumerate(LDIMS)]
    lines.append("")


# ------------------------------------------------------------------------------------------------ Fig. 12
def dynamics(lines):
    """Closed-loop Lyapunov spectra (8 exponents, 1500 time units) of the readouts of numerical test A against the
    fixed-mean KS spectrum and its 95% finite-time range over the same 1500 time units. (a) validation-selected leak
    rate, 12 and 13 qubits, stable readouts: spectra (top) and differences from the KS spectrum (bottom); (b) D_KY of
    every stable readout with 8 and 10 latent dimensions, by number of qubits; (c) VPT against the error of the
    leading exponent, stable readouts with 8 and 10 latent dimensions and at least 10 qubits."""
    from pipeline.lyapunov import finite_time_distribution
    from scipy.stats import spearmanr
    ks = ks_spectrum()
    fm, logs, T = ks["les"][:8], ks["logs"], ks["T"]
    ft = -np.sort(-finite_time_distribution(logs, T, int(round(1500 / T))), axis=1)
    lo, hi = np.quantile(ft[:, :8], 0.025, 0), np.quantile(ft[:, :8], 0.975, 0)
    kyf = np.array([kaplan_yorke(r) for r in ft])
    ky_lo, ky_hi = np.quantile(kyf, [0.025, 0.975])
    s = selected("paper_v2", stage="A", circuit=QUANTUM)
    fig = plt.figure(figsize=(TXT_W, 2.9))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.3, 1, 1], height_ratios=[1.75, 1.0])
    a, b, c = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[:, 1]), fig.add_subplot(gs[:, 2])
    a2 = fig.add_subplot(gs[1, 0], sharex=a)
    k = np.arange(1, 9)
    a.plot(k, fm, "-", color="k", lw=1.0, label="KS equation")
    a.fill_between(k, lo, hi, color=BAND, lw=0, label=f"KS, 95{common.pct()} range")
    for i in range(8):
        a2.fill_between([k[i] - 0.38, k[i] + 0.38], lo[i] - fm[i], hi[i] - fm[i], color=BAND, lw=0, zorder=0)
    a2.axhline(0, color="k", lw=1.0, zorder=1)
    lines += ["## Fig. 12: closed-loop dynamics (experiment A)", "",
              f"fixed-mean KS: les {np.round(fm, 4).tolist()}; 95% band over 1500 tu: lo {np.round(lo, 4).tolist()} "
              f"hi {np.round(hi, 4).tolist()}; KY band {ky_lo:.2f}-{ky_hi:.2f}"]
    new = ["## Fig. 12a, lower part: mean exponents minus the fixed-mean KS exponents", "",
           f"95% band minus KS: lo {np.round(lo - fm, 4).tolist()} hi {np.round(hi - fm, 4).tolist()}"]
    for j, L in enumerate((8, 10, 12, 20)):
        g = s[(s.L == L) & (s.q >= 12) & s.G_stable.astype(bool)]
        E = np.vstack([np.asarray(json.loads(x) if isinstance(x, str) else x)[:8] for x in g.fm_le_qesn])
        a.errorbar(k + (j - 1.5) * 0.12, E.mean(0), yerr=E.std(0), fmt=LMRK[L], ms=2.8, lw=0.7, color=LCOL[L],
                   label=f"{nlat(L)} ({len(g)})")
        a2.errorbar(k + (j - 1.5) * 0.15, E.mean(0) - fm, yerr=E.std(0), fmt=LMRK[L], ms=2.8, lw=0.7, color=LCOL[L])
        lines.append(f"L{L} q>=12 stable selected n {len(g)}: mean les {np.round(E.mean(0), 4).tolist()}; "
                     f"KY mean {g.fm_ky.mean():.3f}; dyn {int(g.G_dyn.sum())}/{len(g)} (of the stable readouts)")
        out = [int(i + 1) for i in range(8) if not lo[i] <= E.mean(0)[i] <= hi[i]]
        new.append(f"L{L}: mean minus KS {np.round(E.mean(0) - fm, 4).tolist()}; std {np.round(E.std(0), 4).tolist()}; "
                   f"mean outside the 95% band at exponents {out}")
    a.axhline(0, color=GREY, lw=0.4)
    a.set_ylabel(r"Lyapunov exponent, $\lambda_i$")
    a.set_xlim(0.45, 8.55)
    a.set_ylim(-0.36, 0.08)
    a.tick_params(labelbottom=False)
    tag(a, "a")
    a.legend(loc="lower left")
    a2.set_xticks(k)
    a2.set_xlabel("index of the exponent, $i$")
    a2.set_ylabel(r"$\lambda_i-\lambda_i^{\rm KS}$")
    r = rows("paper_v2")
    r = r[(r.stage == "A") & r.circuit.isin(QUANTUM) & r.L.isin([8, 10]) & r.G_stable.astype(bool)]
    b.axvspan(ky_lo, ky_hi, color=BAND, lw=0)
    b.axvline(kaplan_yorke(ks["les"]), color="k", lw=0.9, ls="--")
    ky_bins = np.linspace(3.7, 4.6, 46)  # Keep the 0.02 bin width and include the low tail at n=8.
    for q in (8, 10, 12, 13):
        g = r[r.q == q]
        b.hist(g.fm_ky, bins=ky_bins, histtype="step", color=QCOL[q], lw=1.1, density=True, label=f"$n={q}$")
        lines.append(f"L8/L10 all leaks stable q{q}: n {len(g)}, median KY {g.fm_ky.median():.3f}, median LE1 rel err "
                     f"{g.fm_le1_rel_err.median():.3f}, dyn {int(g.G_dyn.sum())}/{len(g)}")
    b.set_xlim(ky_bins[0], ky_bins[-1])
    b.set_xlabel(f"Kaplan{common.dash()}Yorke dimension, " + r"$D_{\rm KY}$")
    b.set_ylabel("probability density")
    tag(b, "b", f"{nlat(8)} and 10")
    b.legend(loc="upper left")
    g = r[r.q >= 10]
    c.scatter(g.fm_le1_rel_err * 100, g.test_vpt_latent_mean, s=3, color=DARK, alpha=0.5, lw=0)
    rho = spearmanr(g.test_vpt_latent_mean, g.fm_le1_rel_err)[0]
    c.set_xscale("log")
    c.set_xticks([0.1, 1, 10], ["0.1", "1", "10"])
    c.set_xlabel(fr"relative error of $\lambda_1$ ({common.pct()})")
    c.set_ylabel("test VPT (LT)")
    tag(c, "c", f"Spearman correlation ${rho:.2f}$")
    lines.append(f"stable L8/L10 q>=10 (all leaks) n {len(g)}: Spearman(VPT, LE1 rel err) {rho:.2f}")
    save(fig, "fig12_dynamics")
    lines.append("")
    lines += new + [""]


# ------------------------------------------------------------------------------------------------ Fig. 13
def best(lines, t_max=8.0):
    """One readout (forecast_best.npz; numerical test B, 10 latent dimensions, C14, 13 qubits, seed 3, 4000 LT, leak
    rate 0.1): true u, decoded RF-QRC forecast, their difference and the NRMSE on one typical test window, shown up to
    t_max (< the truth horizon). Lyapunov numbers: the readout's stored spectrum (1500 time units) against the
    fixed-mean KS spectrum."""
    from pipeline import metrics as M
    z = np.load(OUT / "forecast_best.npz")
    nl = float(z["n_lyap"])
    n = int(min(t_max, float(z["horizon"])) * nl)
    U, Ud = z["U"][:n], z["Ud"][:n]
    e = M.nrmse(U, Ud, float(z["sigma_u"]))
    el = M.nrmse(z["Y"][:n], z["Yh"][:n], float(z["sigma"]))
    v_phys, v_lat = M.vpt_from_error(e, 0.5, nl)[0], M.vpt_from_error(el, 0.5, nl)[0]
    t = np.arange(n) / nl
    x = np.linspace(0, float(z["Lx"]), U.shape[1], endpoint=False)
    vmax = np.abs(U).max()
    fig, axs = plt.subplots(1, 4, figsize=(TXT_W, 2.25), sharey=True, gridspec_kw={"width_ratios": [1, 1, 1, 0.75]})
    panels = [(U, "a", "true field, $u$", vmax, "RdBu_r"), (Ud, "b", "decoded forecast", vmax, "RdBu_r"),
              (Ud - U, "c", "error", vmax, "PuOr_r")]
    ims = []
    for ax, (F, letter, title, vm, cm) in zip(axs, panels):
        ims.append(ax.pcolormesh(x, t, F, cmap=cm, vmin=-vm, vmax=vm, shading="auto", rasterized=True))
        tag(ax, letter, title)
        ax.set_xlabel("$x$")
        ax.grid(False)
    fig.colorbar(ims[1], ax=axs[:2], fraction=0.045, pad=0.02, aspect=28)
    fig.colorbar(ims[2], ax=axs[2], fraction=0.09, pad=0.04, aspect=28)
    d = axs[3]
    d.plot(e, t, color=LCOL[10], lw=1.0, label="physical field")
    d.plot(el, t, color=GREY, lw=0.8, ls="--", label="latent state")
    d.axvline(0.5, color="k", lw=0.6, ls=":")
    d.set_xlim(0, 2)                    # both curves stay inside the axes up to t_max (maxima 1.85)
    d.set_xticks([0, 0.5, 1, 1.5, 2])
    d.set_xlabel("NRMSE")
    tag(d, "d", "normalized error")
    d.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none", framealpha=1, borderpad=0.2)
    for ax in axs:
        ax.axhline(v_phys, color="k", lw=0.9, ls="--")
    axs[0].text(0.3, v_phys + 0.12, f"VPT {v_phys:.2f} LT", fontsize=FS_SMALL, color="k",
                bbox=dict(fc="white", ec="none", pad=1.0))
    axs[0].set_ylabel("$t$ (LT)")
    axs[0].set_ylim(0, t[-1])
    save(fig, "fig13_best", dpi=300)
    les, fm = z["les"], ks_spectrum()["les"]
    ky, kyf = kaplan_yorke(les), kaplan_yorke(fm)
    d = rows("paper_v2")
    g = d[(d.stage == "B") & (d.L == 10) & (d.circuit == 140) & (d.seed == 3) & (d.train_lt == 4000)].iloc[0]
    h = np.load(cache_dir() / "window_horizons_test.npz")["discretisation"]
    lines += ["## Fig. 13: experiment B, L10 C14 q13 seed 3, 4000 LT, leak 0.1", "",
              f"lambda {float(z['lam']):g}; window {int(z['window'])} (truth horizon {(round(float(z['horizon']) * float(z['n_lyap'])) - 1) / float(z['n_lyap']):.2f} LT from the first prediction): VPT "
              f"physical {v_phys:.2f}, latent {v_lat:.2f} (stored {float(z['vpt_stored']):.2f})",
              f"all 72 windows: valid VPT (capped at horizon) {cap_common(g.win, h)[0].mean():.2f}; gates stable "
              f"{g.G_stable} stats {g.G_stats} dyn {g.G_dyn}",
              f"LE1 {les[0]:.4f} vs KS fixed mean {fm[0]:.4f} (error {abs(les[0] / fm[0] - 1) * 100:.1f}%); "
              f"KY {ky:.3f} vs {kyf:.3f} (error {abs(ky / kyf - 1) * 100:.1f}%)", ""]


# ------------------------------------------------------------------------------------------------ Fig. 14
def sampling(lines):
    """Finite sampling: mean test VPT of the readout of Fig. 13 (numerical test B,
    10 latent dimensions, C14, 13 qubits, seed 3, 4000 LT, leak rate 0.1; trained on exact probabilities) against
    the number of measurements per time step. One multinomial realization per test window and number of
    measurements; 72 test windows; VPT capped at each window's numerical horizon with the common clock. The plotted
    values and the NUMBERS lines come from one file, shot_noise_vpt_capped.json (analysis/shot_noise_summary.py)."""
    d = json.loads((OUT / "shot_noise_vpt_capped.json").read_text())
    # The exact control is stored as JSON null (current shot_noise.py) or as Infinity (archived files); accept both.
    # Any other non-finite count is rejected.
    def exact(s):
        return s is None or (isinstance(s, (int, float)) and np.isinf(s) and s > 0)
    assert all(exact(r["shots"]) or np.isfinite(r["shots"]) for r in d["results"]), "invalid measurement count"
    fin = [r for r in d["results"] if not exact(r["shots"])]
    ex = [r for r in d["results"] if exact(r["shots"])]
    assert len(fin) == 5 and len(ex) == 1 and d["n_windows"] == 72 and d["realizations_per_window_and_count"] == 1
    ex = ex[0]
    m = np.array([r["shots"] for r in fin])
    v = np.array([r["vpt_capped_mean"] for r in fin])
    lo, hi = np.array([r["vpt_capped_min"] for r in fin]), np.array([r["vpt_capped_max"] for r in fin])
    one = float(d["one_step_lt"])
    fig, ax = plt.subplots(figsize=(COL_W, 2.35))
    ax.axhline(ex["vpt_capped_mean"], color="k", lw=1.0, ls="--")
    ax.axhline(one, color=GREY, lw=0.9, ls=":")
    ax.text(1.4e3, ex["vpt_capped_mean"] * 1.25, "exact probabilities", fontsize=FS_SMALL, va="bottom")
    ax.text(2.2e6, one * 0.80, "one time step", fontsize=FS_SMALL, va="top", ha="center", color=DARK)
    ax.vlines(m, lo, hi, color=LCOL[10], lw=0.9, alpha=0.6)
    ax.plot(m, v, "s-", color=LCOL[10], ms=4, lw=1.1, label="sampled probabilities (mean)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(5e2, 2e7)
    ax.set_xticks(m)
    ax.minorticks_off()
    ax.set_ylim(6e-3, 15)
    ax.set_yticks([1e-2, 1e-1, 1, 10])
    ax.set_xlabel("measurements per time step")
    ax.set_ylabel("test VPT (LT)")
    ax.legend(handles=[Line2D([], [], color=LCOL[10], marker="s", ms=4, lw=1.1, label="mean over the windows"),
                       Line2D([], [], color=LCOL[10], lw=0.9, alpha=0.6, label="lowest to highest window")],
              loc="center left", bbox_to_anchor=(0.0, 0.62))
    save(fig, "fig14_sampling")
    lines += ["## Fig. 14: finite sampling, readout of Fig. 13 (B_L10_c140_q13_s3, 4000 LT, leak 0.1), 72 windows, one "
              "realization per window and count; VPT capped with the common clock (shot_noise_vpt_capped.json)", "",
              "| measurements per step | mean capped VPT (LT) | lowest-highest window | windows failing at the first "
              "sampled step |", "|---|---|---|---|"]
    lines += [f"| {r['shots']:.0e} | {r['vpt_capped_mean']:.4f} | {r['vpt_capped_min']:.4f}-{r['vpt_capped_max']:.4f} | "
              f"{r['n_windows_one_step']} |" for r in fin]
    lines += [f"| exact | {ex['vpt_capped_mean']:.4f} | {ex['vpt_capped_min']:.4f}-{ex['vpt_capped_max']:.4f} | "
              f"{ex['n_windows_one_step']} |", f"one time step = {one:.4f} LT", ""]


# ------------------------------------------------------------------------------------------------ tables
def tables(lines):
    """Tables S2 and S3 of the Supplemental Material of the paper: leading Lyapunov exponents (exact latent spectra
    and the KS spectra), and the selected readouts of test A with 12 and 13 qubits. The second table also prints the
    mean VPT, which Table S3 does not hold."""
    full, fixed = ks_spectrum(False), ks_spectrum(True)
    fmt = lambda v: " | ".join(f"{x:.4f}" for x in v)
    lines += ["## Table S2 of the Supplemental Material: leading Lyapunov exponents and D_KY (latent rows: exact "
              "float64 derivatives)", "",
              "| | l1 | l2 | l3 | l4 | l5 | l6 | l7 | l8 | KY | max 95% half-width |", "|" + "---|" * 11,
              f"| KS full state | {fmt(full['les'][:8])} | {full['ky']:.3f} | {max(full['ci'][:8]):.4f} |",
              f"| KS fixed mean | {fmt(fixed['les'][:8])} | {fixed['ky']:.3f} | {max(fixed['ci'][:8]):.4f} |"]
    for L in LDIMS:
        z = latent_les(L)
        le = np.asarray(z["les"][:8])
        pad = " | ".join(["--"] * (8 - len(le)))
        lines.append(f"| latent L{L} | {fmt(le)}{' | ' + pad if pad else ''} | {z['ky']:.3f} | "
                     f"{max(z['ci95'][:len(le)]):.4f} |")
    lines.append("")
    s = selected("paper_v2", stage="A", circuit=QUANTUM)
    lines += ["## Table S3 of the Supplemental Material: experiment A at q 12 / 13 (C11/C13/C14 x 3 seeds, "
              "validation-selected leak)", "",
              "| L | VPT q12 / q13 | PASS (of 9) q12 / q13 | median lambda q12 / q13 | median leak q12 / q13 |",
              "|---|---|---|---|---|"]
    for L in LDIMS:
        g = {q: s[(s.L == L) & (s.q == q)] for q in (12, 13)}
        lines.append(f"| {L} | {g[12].test_vpt_latent_mean.mean():.2f} / {g[13].test_vpt_latent_mean.mean():.2f} | "
                     f"{int(g[12].PASS.sum())} / {int(g[13].PASS.sum())} | "
                     f"1e{np.median(np.log10(g[12]['lambda'])):.0f} / 1e{np.median(np.log10(g[13]['lambda'])):.0f} | "
                     f"{g[12].leak.median():g} / {g[13].leak.median():g} |")
    lines.append("")


ALL = {"field": field, "latent": latent, "factorial": factorial, "variance": variance, "mechanism": mechanism,
       "bandwidth": bandwidth, "training": training, "longterm": longterm, "floors": floors_fig,
       "dynamics": dynamics, "best": best, "sampling": sampling, "tables": tables}


def main():
    style()
    what = sys.argv[1:] or list(ALL)
    unknown = set(what) - set(ALL)
    if unknown:
        raise SystemExit(f"unknown: {sorted(unknown)}; choose from {list(ALL)}")
    lines = ["# Numbers shown in or quoted with the figures (generated by analysis/make_figures.py)", ""]
    for w in what:
        ALL[w](lines)
    FIG.mkdir(parents=True, exist_ok=True)
    # A subset run writes its own file, so that it never overwrites the complete record.
    # Verified numbers added by hand are kept separately in figures/NUMBERS_additional.md.
    name = "NUMBERS.md" if set(what) == set(ALL) else "NUMBERS_" + "_".join(what) + ".md"
    lines += ["", "Further verified numbers (common clock, finite sampling, Fig. 13 windows): NUMBERS_additional.md."]
    (FIG / name).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
