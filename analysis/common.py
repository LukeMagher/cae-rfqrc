"""Paths, loaders and plot style shared by the analysis scripts.

Every analysis script is run from the repository root as ``python analysis/<script>.py``. Inputs are read from, and
outputs written to, the data root (``data/`` by default, or $CAE_QESN_DATA):

    <data>/cache/pipeline_data_<hash>/     KS data, encodings, reference spectra and statistics (pipeline prepare)
    <data>/experiments/<name>/             pipeline experiments (paper_v2, scale_leak)
    <data>/analysis/                       intermediate files written by the analysis scripts
Figures go to <repo>/figures/.

Loaders:
    rows(exp)          every tested readout (one row per task x leak x training length; lambda chosen on validation),
                       joined with the gated report (summary/gated/readouts.csv)
    selected(exp, ...) per (L, circuit, q, seed, training length): the readout of the leak rate with the largest
                       validation VPT among all the leak rates
    boot_mean(df)      mean test VPT and 95% cluster-bootstrap interval over seeds x test windows
"""
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
REPO = Path(__file__).resolve().parents[1]
for _p in (REPO / "QESN", REPO):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.config import DATA_ROOT, data_key, digest, load_config, resolve_data  # noqa: E402

CONFIGS = REPO / "pipeline" / "configs"
EXP = DATA_ROOT / "experiments"
OUT = DATA_ROOT / "analysis"
FIG = REPO / "figures"

QUANTUM = [110, 130, 140]          # Sim et al. circuits C11, C13, C14 (experiment A without the GHZ reservoir)


def config(name="paper"):
    return load_config(CONFIGS / f"{name}.yaml")


@lru_cache(None)
def store(name="paper"):
    """pipeline DataStore of a configuration (paper / scale_leak share their data; fine = fine-dt data)."""
    from pipeline.data import DataStore
    return DataStore(config(name), log=lambda *a: None)


def cache_dir(name="paper"):
    """Folder of the data of a configuration in the cache, as pipeline.data.DataStore names it."""
    cfg = config(name)
    return resolve_data(cfg["cache_dir"]) / f"pipeline_data_{digest(data_key(cfg))}"


def out_path(*parts):
    p = OUT.joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _arr(v):
    return np.asarray(json.loads(v) if isinstance(v, str) else v, dtype=float)


@lru_cache(None)
def rows(exp):
    out = []
    for f in sorted((EXP / exp / "tasks").glob("*/result.json")):
        r = json.loads(f.read_text())
        for x in r["rows"]:
            x = dict(x)
            x["exp"] = exp
            x["win"] = _arr(x.pop("test_vpt_latent_all"))
            x["le_all"] = _arr(x["le_qesn_all"]) if x.get("le_qesn_all") not in (None, "") else None
            x["train_lt"] = float(x["train_lt"])
            out.append(x)
    d = pd.DataFrame(out)
    d["screen_failed"] = d.get("screen_failed", pd.Series(0, index=d.index)).fillna(0).astype(int)
    g = gates(exp)
    if g is not None:
        d = d.merge(g, on=["task_id", "leak", "train_lt"], how="left")
    return d


@lru_cache(None)
def gates(exp):
    f = EXP / exp / "summary/gated/readouts.csv"
    if not f.exists():
        return None
    g = pd.read_csv(f, usecols=lambda c: c in ("task_id", "leak", "train_lt", "G_stable", "G_stats", "G_dyn", "PASS",
                                                "fm_ky", "fm_le1_rel_err", "fm_le_qesn", "d_lt_w1_latent",
                                                "d_lt2_w1_u", "d_lt2_spectrum_err", "d_lt2_hellinger_joint"))
    g["train_lt"] = g["train_lt"].astype(float)
    return g


def selected(exp, keys=("L", "circuit", "q", "seed", "train_lt"), **filt):
    """Readout selected on validation for each configuration and seed (tests A and S of the paper).

    The selection has two steps (Sec. III C and Appendix A of the paper).
    1. For each leak rate, the pipeline selects beta_0 on validation (pipeline/runner.py). In test S it takes the first
       of the three highest-ranked values that passes the stability screen; if none passes, it keeps the
       highest-ranked value and sets ``screen_failed``. Each row of ``rows(exp)`` is the outcome of this step for one
       leak rate.
    2. This function selects, for each group of ``keys``, the leak rate with the largest mean validation VPT among
       all the leak rates, whether ``screen_failed`` is set or not.

    ``filt`` restricts the rows before the selection, e.g. ``stage="A", circuit=[110, 130, 140]``; the rows of
    different tests share the keys, so one test is selected at a time. In a tie, the first row in the stored order is
    selected, which is the smaller leak rate of a task. The result is ordered by ``keys``.
    """
    d = rows(exp)
    for k, v in filt.items():
        d = d[d[k].isin(v if isinstance(v, (list, tuple, set)) else [v])]
    return d.loc[d.groupby(list(keys)).val_vpt_mean.idxmax()].reset_index(drop=True)


def _boot(D, n=4000, seed=1):
    """Cluster bootstrap over rows (seeds) and columns (windows) of D."""
    rng = np.random.default_rng(seed)
    D = np.atleast_2d(np.asarray(D, float))
    s, w = D.shape
    b = np.array([D[np.ix_(rng.integers(0, s, s), rng.integers(0, w, w))].mean() for _ in range(n)])
    lo, hi = np.quantile(b, [0.025, 0.975])
    return float(D.mean()), float(lo), float(hi)


def boot_mean(df):
    return _boot(np.vstack(df["win"].to_list()))


def kaplan_yorke(les):
    les = np.asarray(les)
    c = np.cumsum(les)
    j = int(np.max(np.where(c >= 0)[0])) if (c >= 0).any() else -1
    return j + 1 + c[j] / abs(les[j + 1]) if 0 <= j < len(les) - 1 else float(len(les))


USETEX = False                      # set by style(): True when the text is typeset by LaTeX
FS_LABEL, FS_TICK, FS_SMALL = 8, 7, 6.5   # the only font sizes (pt): axis labels and panel tags; ticks; legends and notes


def tex_available():
    """True when matplotlib can typeset the text with LaTeX (set CAE_QESN_USETEX=0 to force the fallback)."""
    import shutil
    return os.environ.get("CAE_QESN_USETEX", "1") != "0" and all(shutil.which(x) for x in ("latex", "kpsewhich"))


def style(usetex=None):
    """One style for every figure: Computer Modern for text and mathematics (the default LaTeX font), three font
    sizes (FS_LABEL, FS_TICK, FS_SMALL), a fixed page width and constrained layout (no tight bounding box, so every
    figure included at the same width has the same font sizes in print). With a TeX installation the text is typeset
    by LaTeX; otherwise matplotlib's own Computer Modern fonts (cmr10 and mathtext 'cm') are used."""
    import matplotlib as mpl
    global USETEX
    USETEX = tex_available() if usetex is None else bool(usetex)
    mpl.rcParams.update({
        "font.size": FS_LABEL, "axes.labelsize": FS_LABEL, "axes.titlesize": FS_LABEL, "figure.titlesize": FS_LABEL,
        "legend.fontsize": FS_SMALL, "legend.title_fontsize": FS_SMALL, "xtick.labelsize": FS_TICK,
        "ytick.labelsize": FS_TICK, "axes.titlepad": 4.0, "axes.labelpad": 3.0,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4, "xtick.major.size": 3.0, "ytick.major.size": 3.0, "xtick.minor.size": 1.8,
        "ytick.minor.size": 1.8, "lines.linewidth": 1.4, "lines.markersize": 4, "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False, "legend.handlelength": 1.6, "legend.handletextpad": 0.5,
        "legend.labelspacing": 0.35, "legend.columnspacing": 1.2, "legend.borderaxespad": 0.3,
        "axes.grid": True, "grid.color": "#e6e6e3", "grid.linewidth": 0.5,
        "figure.constrained_layout.use": True, "figure.constrained_layout.w_pad": 0.03,
        "figure.constrained_layout.h_pad": 0.03, "figure.constrained_layout.wspace": 0.03,
        "figure.constrained_layout.hspace": 0.03, "savefig.bbox": None, "savefig.pad_inches": 0.0,
        "pdf.fonttype": 42, "figure.dpi": 150,
    })
    if USETEX:
        mpl.rcParams.update({"text.usetex": True, "font.family": "serif", "font.serif": ["Computer Modern Roman"]})
    else:
        mpl.rcParams.update({"text.usetex": False, "font.family": "serif", "font.serif": ["cmr10"],
                             "mathtext.fontset": "cm", "axes.unicode_minus": False,
                             "axes.formatter.use_mathtext": True})


def bf(s):
    """Bold text (panel tags) in either text mode."""
    return r"\textbf{%s}" % s if USETEX else r"$\mathbf{%s}$" % s


def pct():
    """Percent sign in either text mode."""
    return r"\%" if USETEX else "%"


def dash():
    """En dash (ranges, double names); cmr10 has no en-dash glyph at its Unicode position, hence the hyphen."""
    return "--" if USETEX else "-"


C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
GREY, DARK = "#8a8985", "#52514e"
COL_W, TXT_W = 3.4, 7.0
