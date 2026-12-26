"""Written outputs: the tables of the gated report (pipeline/gated.py), the record of the latent Lyapunov exponents
(analysis/latent_lyapunov_exact.py) and the rows of the leading-direction analysis (analysis/topk_directions.py).

The checks on made-up tables need no data. Three checks read stored data: the grids of tests A and S, and the archived
logs of the latent exponents.

    python -m pytest tests -q
"""
import json
import warnings
from itertools import product
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pipeline import gated
from pipeline.config import DATA_ROOT

FACTOR_LEVELS = {"L": [8, 12], "circuit": [140, 3140, 3141], "q": [10, 12], "leak": [0.1, 1.0], "seed": [0, 1]}
N_WINDOWS = 4


def _readouts(levels=FACTOR_LEVELS, seed=0):
    """A made-up table of readouts on the complete grid of `levels`, with the columns that the report reads."""
    rng = np.random.default_rng(seed)
    rows = []
    for L, c, q, leak, s in product(*levels.values()):
        w = rng.uniform(0.5, 5.0, N_WINDOWS) + 0.3 * q + 0.001 * c * leak
        stable = int(rng.random() < 0.8)
        rows.append({"stage": "A", "L": L, "circuit": c, "q": q, "leak": leak, "seed": s, "train_lt": 2000.0,
                     "test_vpt_latent_all": json.dumps(w.round(4).tolist()), "test_vpt_latent_mean": float(w.mean()),
                     "test_vpt_physical_mean": float(w.mean()) - 0.05, "val_vpt_mean": float(w.mean()) + 0.1,
                     "vpt_norm": float(w.mean()) / 6.0, "has_longterm": 1, "d_repro_dw1": 0.0,
                     "G_stable": stable, "G_stats": stable, "G_dyn": stable, "PASS": stable,
                     "p_stable_runs": float(stable), "fm_le1_rel_err": 0.05, "fm_ky": 4.2, "fm_le_tail_err": 0.01,
                     "d_lt_w1_latent": 0.1, "x_lt2_spectrum_err": 0.5, "x_lt2_hellinger_joint": 0.5})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------- labels of the report tables
def test_report_prints_circuit_identifiers_as_exact_integers():
    ids = [140.0, 3100.0, 3140.0, 3141.0, 3142.0, 3143.0, 3144.0, 3205.0, 3206.0, 3207.0]
    t = pd.DataFrame({"factor": ["circuit"] * len(ids) + ["leak"] * 2, "level": ids + [0.02, 1.0],
                      "a": ids + [0.02, 0.05], "b": ids[1:] + [3209.0, 0.05, 1.0], "vpt": ids + [np.nan, 2.0],
                      "train_lt": [1000.0] * 12})
    assert t.level.dtype.kind == "f"                              # as in marginals_A.csv: one column for all factors
    cells = [[c.strip() for c in line.strip("|").split("|")] for line in gated._md(t).splitlines()[2:]]
    level, a, b, vpt, train = (list(col) for col in list(zip(*cells))[1:])
    assert level == ["140", "3100", "3140", "3141", "3142", "3143", "3144", "3205", "3206", "3207", "0.02", "1"]
    assert len(set(level)) == len(level) and len(set(a)) == len(a)
    assert b[:10] == ["3100", "3140", "3141", "3142", "3143", "3144", "3205", "3206", "3207", "3209"]
    # the other columns keep three significant digits, and a missing value an empty cell
    assert vpt[:3] == ["140", "3.1e+03", "3.14e+03"] and vpt[-2:] == ["", "2"]
    assert set(train) == {"1e+03"}


def test_report_labels_of_integer_columns_and_headers_are_unchanged():
    t = pd.DataFrame({"L": [8, 12], 140: [1.0, 0.25], 3140: [0.5, np.nan], 3141: [2.0, 3.0]})
    assert gated._md(t) == ("| L | 140 | 3140 | 3141 |\n|---|---|---|---|\n"
                            "| 8 | 1 | 0.5 | 2 |\n| 12 | 0.25 |  | 3 |\n")
    assert gated._md(t.iloc[:0]) == "_(empty)_\n"


# ------------------------------------------------------------------------------- balanced variance decomposition
def test_variance_decomposition_on_a_complete_grid():
    df = _readouts()
    assert gated.complete_grid(df)
    vd = gated.variance_decomposition(df).set_index("term").eta2
    # independent calculation on the array (L, circuit, q, leak, seed, window)
    Y = gated.window_matrix(df).reshape(*[len(v) for v in FACTOR_LEVELS.values()], N_WINDOWS)
    mu, sst = Y.mean(), ((Y - Y.mean()) ** 2).sum()
    names = list(FACTOR_LEVELS) + ["window"]

    def effect(*keep):
        axes = tuple(i for i, n in enumerate(names) if n not in keep)
        return Y.mean(axis=axes, keepdims=True) - mu

    for i, n in enumerate(names):
        np.testing.assert_allclose(vd[n], (effect(n) ** 2).sum() * Y.size / Y.shape[i] / sst, rtol=1e-10)
    for a, b in [("L", "circuit"), ("L", "q"), ("L", "leak"), ("circuit", "q"), ("circuit", "leak"), ("q", "leak"),
                 ("L", "window")]:
        inter = effect(a, b) - effect(a) - effect(b)
        n_cells = Y.shape[names.index(a)] * Y.shape[names.index(b)]
        np.testing.assert_allclose(vd[f"{a} x {b}"], (inter ** 2).sum() * Y.size / n_cells / sst, rtol=1e-10)
    assert list(vd.index) == ["L", "circuit", "q", "leak", "seed", "window", "L x circuit", "L x q", "L x leak",
                              "circuit x q", "circuit x leak", "q x leak", "L x window", "residual (higher order)"]
    np.testing.assert_allclose(vd.sum(), 1.0, rtol=1e-12)
    assert 0.0 < vd["residual (higher order)"] < 1.0
    # the same number of readouts in every cell is still a complete grid
    assert gated.complete_grid(pd.concat([df, df], ignore_index=True))


def test_variance_decomposition_refuses_an_incomplete_grid():
    df = _readouts()
    for incomplete in (df.iloc[1:],                                             # one readout missing
                       df[~((df.circuit == 3141) & (df.L == 12))],              # a circuit tested for one L only
                       pd.concat([df, df.iloc[:1]], ignore_index=True),         # one readout twice
                       df.iloc[:0]):
        assert not gated.complete_grid(incomplete)
        with pytest.raises(ValueError, match="complete grid"):
            gated.variance_decomposition(incomplete)


# ------------------------------------------------------------------------------- the report
@pytest.fixture
def report(tmp_path, monkeypatch):
    """gated_report on a made-up table of readouts; returns (text of report.md, output folder)."""
    horizon = np.linspace(5.0, 8.0, N_WINDOWS)

    def write(df, name):
        df = df.copy()
        df.attrs["horizon"] = horizon
        monkeypatch.setattr(gated, "build_readouts", lambda *a, **k: df)
        monkeypatch.setattr(gated.R, "window_horizons", lambda store, split: {
            "butterfly": 2.0 * horizon, "butterfly_censored": np.zeros(N_WINDOWS),
            "discretisation": horizon, "discretisation_censored": np.zeros(N_WINDOWS)})
        exp = SimpleNamespace(cfg={"name": name, "stages": {"D": {"reference_circuit": None}}}, dir=tmp_path,
                              log=lambda *a: None)
        with warnings.catch_warnings():
            warnings.simplefilter("error")                                     # e.g. the mean of an all-NaN column
            gated.gated_report(exp, store=None, gates={**gated.GATES, "n_boot": 20})
        out = tmp_path / "summary" / "gated"
        return (out / "report.md").read_text(), out
    return write


SENTENCE = "does not form a complete grid. We report the marginal means."


def test_report_of_a_complete_grid_keeps_the_variance_decomposition(report):
    text, out = report(_readouts(), "paper_v2")
    assert "### Variance decomposition of per-window VPT (balanced design; shares sum to 1)\n| term | eta2 |" in text
    assert SENTENCE not in text
    vd = pd.read_csv(out / "variance_A.csv")
    np.testing.assert_allclose(vd.eta2.sum(), 1.0, rtol=1e-12)
    assert "Reproduction check of the long-term re-runs: max |dW1| = 0.00e+00." in text
    assert "| circuit | 3140 |" in text and "| circuit | 3141 |" in text and "e+03" not in text


def test_report_of_an_incomplete_grid_gives_the_marginal_means_only(report, tmp_path):
    df = _readouts()
    df = df[~((df.circuit == 3141) & (df.L == 12))].reset_index(drop=True)
    df["d_repro_dw1"] = np.nan                                                # no repeated long-term calculation
    stale = tmp_path / "summary" / "gated" / "variance_A.csv"
    stale.parent.mkdir(parents=True)
    stale.write_text("term,eta2\nL,1.0\n")                                    # table of an earlier report
    text, out = report(df, "scale_leak")
    assert f"Test S {SENTENCE}\n" in text
    assert "Variance decomposition" not in text and "eta2" not in text
    assert not stale.exists() and (out / "marginals_A.csv").is_file()
    assert "### Marginals" in text and "| circuit | 3140 | 16 |" in text and "| circuit | 3141 | 8 |" in text
    assert "No independent long-term comparison is available.\n" in text and "nan" not in text
    # another configuration is named by its stage
    text, _ = report(df, "my_grid")
    assert f"Stage A of the experiment `my_grid` {SENTENCE}\n" in text


@pytest.mark.data("experiments/paper_v2", results=True)
def test_stored_grid_of_test_a_is_complete():
    r = pd.read_csv(DATA_ROOT / "experiments/paper_v2/summary/gated/readouts.csv")
    a = r[r.stage == "A"]
    assert len(a) == 5 * 4 * 6 * 6 * 3 and gated.complete_grid(a)


@pytest.mark.data("experiments/scale_leak", results=True)
def test_stored_grid_of_test_s_is_incomplete():
    r = pd.read_csv(DATA_ROOT / "experiments/scale_leak/summary/gated/readouts.csv")
    a = r[r.stage == "A"]
    assert not gated.complete_grid(a)
    assert len(a) < np.prod([a[c].nunique() for c in gated.FACTORS + ["seed"]])


# ------------------------------------------------------------------------------- latent Lyapunov exponents
RECORD_KEYS = ["L", "variant", "T", "eps", "n_steps", "m", "les", "ci95", "ky", "stored_reference", "stored_ky",
               "seconds"]


def test_latent_lyapunov_record_holds_no_spectrum_of_the_ks_equation():
    import latent_lyapunov_exact as lle
    rng = np.random.default_rng(0)
    logs = rng.normal(-0.5, 1.0, (50, 4)) - np.arange(4)
    rec = lle.record(8, "X", 20.0, 1e-6, 50, 4, logs, np.array([0.05, 0.0, -0.01, -0.2]), 1.5)
    assert list(rec) == RECORD_KEYS
    assert not any("physical" in k or "fixed_mean" in k for k in rec)
    assert not hasattr(lle, "PHYS_FIXED_MEAN")
    np.testing.assert_allclose(rec["les"], logs.sum(0) / (50 * 20.0), rtol=1e-13)
    json.dumps(rec)                                                           # the record is written as JSON


@pytest.mark.data("analysis/latent_les", results=True)
@pytest.mark.parametrize("L", [6, 8, 10, 12, 20])
def test_stored_latent_exponents_follow_from_the_stored_logs(L):
    """The stored exponents, half-widths and dimension are those of the stored logs. A stored file may hold further
    keys, which nothing reads."""
    import latent_lyapunov_exact as lle
    stem = DATA_ROOT / "analysis" / "latent_les" / f"L{L}_X_T20_eps1e-06"
    d = json.loads(stem.with_suffix(".json").read_text())
    logs = np.load(stem.with_suffix(".npz"))["logs"]
    rec = lle.record(d["L"], d["variant"], d["T"], d["eps"], d["n_steps"], d["m"], logs, d["stored_reference"],
                     d["seconds"])
    assert set(RECORD_KEYS) <= set(d) and logs.shape == (d["n_steps"], d["m"])
    for k in ("les", "ci95", "ky", "stored_ky"):
        np.testing.assert_allclose(rec[k], d[k], rtol=1e-10, atol=1e-13)


# ------------------------------------------------------------------------------- leading-direction analysis
def test_topk_rows_are_replaced_on_a_repeated_calculation(tmp_path):
    from topk_directions import write_rows
    path = tmp_path / "topk_directions.jsonl"
    first = [{"exp": "k1", "fm": "leg5", "k": k, "test_vpt": 1.0 + k} for k in (10, 30)]
    other = [{"exp": "k1", "fm": "c140-q10-s0", "k": k, "test_vpt": 2.0 + k} for k in (10, 30)]
    path.write_text("".join(json.dumps(r, separators=(", ", ":  ")) + "\n" for r in first[:1] + other + first[1:]))
    kept = path.read_text().splitlines()[1:3]
    new = [{"fm": "leg5", "k": k, "test_vpt": 5.0 + k} for k in (10, 30, 100)]
    for _ in range(2):                                                         # a second repetition changes nothing
        write_rows(path, new)
        lines = path.read_text().splitlines()
        rows = [json.loads(x) for x in lines]
        assert [(r["fm"], r["k"]) for r in rows] == [("leg5", 10), ("c140-q10-s0", 10), ("c140-q10-s0", 30),
                                                     ("leg5", 30), ("leg5", 100)]
        assert lines[1:3] == kept                                              # the other rows keep their text
        assert [r for r in rows if r["fm"] == "leg5"] == new
        assert path.read_text().endswith("\n") and list(tmp_path.iterdir()) == [path]
    # rows that an earlier version appended twice: one row for each key remains
    path.write_text("".join(json.dumps(r) + "\n" for r in first + other + first))
    write_rows(path, new[:2])
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    assert rows == new[:2] + other
    # a new file
    write_rows(tmp_path / "new.jsonl", new)
    assert [json.loads(x) for x in (tmp_path / "new.jsonl").read_text().splitlines()] == new
