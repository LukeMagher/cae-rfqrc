"""Selection of the readouts on validation (analysis/common.py, selected) against the stored task records.

The selection has two steps (Sec. III C and Appendix A of the paper). For each leak rate, the pipeline selects the
Tikhonov parameter on validation; in test S it takes the first of the three highest-ranked values that passes the
stability screen and, if none passes, keeps the highest-ranked value, which is then flagged. Then, for each
configuration and seed, the leak rate with the largest mean validation VPT is selected among all the leak rates.

These checks read stored data: tests A (experiment paper_v2) and S (experiment scale_leak).

    python -m pytest tests -q
"""
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from pipeline.config import DATA_ROOT

EXP = DATA_ROOT / "experiments"
SCALE = {3140: 0.25, 3100: 0.5, 140: 1.0, 3143: 1.25, 3141: 1.5, 3142: 2.0, 3144: 2.5}    # circuit -> input scaling
N_TEST_S = 137                                                                           # quantum tasks of test S
REFERENCE = Path(__file__).with_name("reference_test_s_selection.csv")


def _records(exp, stage, circuits):
    """The task records of an experiment, read without the analysis helpers: {task id: result.json}."""
    out = {}
    for f in sorted((EXP / exp / "tasks").glob("*/result.json")):
        r = json.loads(f.read_text())
        if r["task"]["stage"] == stage and r["task"]["circuit"] in circuits:
            out[r["id"]] = r
    return out


def _largest_validation_vpt(rows):
    """The row (one per leak rate) with the largest mean validation VPT; the first one in a tie."""
    best = rows[0]
    for x in rows[1:]:
        if x["val_vpt_mean"] > best["val_vpt_mean"]:
            best = x
    return best


def _by_task(frame):
    return {r.task_id: (float(r.leak), float(r["lambda"])) for _, r in frame.iterrows()}


@pytest.mark.data("experiments/paper_v2", results=True)
def test_selected_matches_the_records_of_test_a():
    """Test A, circuits C11, C13 and C14 (the selection behind the figures): the helper selects, for every task, the
    leak rate with the largest validation VPT of the task record."""
    from common import QUANTUM, selected
    s = selected("paper_v2", stage="A", circuit=QUANTUM)
    rec = _records("paper_v2", "A", QUANTUM)
    assert len(rec) == 270 and len(s) == 270                        # 5 latent dimensions x 3 circuits x 6 x 3 seeds
    direct = {}
    for tid, r in rec.items():
        assert len(r["rows"]) == 6                                  # one row per leak rate
        b = _largest_validation_vpt(r["rows"])
        direct[tid] = (float(b["leak"]), float(b["lambda"]))
    assert _by_task(s) == direct
    keys = list(zip(s.L, s.circuit, s.q, s.seed))
    assert keys == sorted(keys)                                     # ordered by configuration and seed
    # the one tie on validation (leak rates 0.3 and 0.5): the first leak rate
    assert direct["A_L6_c130_q8_s0"][0] == 0.3
    # mean test VPT at 13 qubits (figures/NUMBERS.md: 4.58 and 5.09 LT)
    m = s[s.q == 13].groupby("L").test_vpt_latent_mean.mean()
    assert abs(m[8] - 4.57573) < 5e-6 and abs(m[10] - 5.09476) < 5e-6


@pytest.mark.data("experiments/scale_leak", results=True)
def test_s_selection_matches_table_records_and_reference():
    """Test S: the 137 selections of the helper, of analysis/input_scale_table.py, of the task records and of the
    reference list tests/reference_test_s_selection.csv agree by task, leak rate and Tikhonov parameter."""
    import input_scale_table
    from common import selected
    assert input_scale_table.SCALE == SCALE
    helper = selected("scale_leak", circuit=list(SCALE))
    table = input_scale_table.selection()
    rec = _records("scale_leak", "A", SCALE)
    assert len(rec) == N_TEST_S, f"{len(rec)} of {N_TEST_S} task records of test S in the data root"
    direct, vpt = {}, {}
    for tid, r in rec.items():
        assert len(r["rows"]) == 5                                  # one row per leak rate
        b = _largest_validation_vpt(r["rows"])
        direct[tid] = (float(b["leak"]), float(b["lambda"]))
        vpt[tid] = float(b["test_vpt_latent_mean"])
    with open(REFERENCE) as f:
        ref = list(csv.DictReader(f))
    reference = {x["task_id"]: (float(x["leak"]), float(x["lambda"])) for x in ref}
    assert len(reference) == N_TEST_S
    assert _by_task(helper) == direct
    assert _by_task(table) == direct
    assert reference == direct
    for x in ref:
        assert abs(vpt[x["task_id"]] - float(x["test_vpt"])) < 5e-6
    # a readout flagged by the stability screen is selected when it has the largest validation VPT (4 tasks)
    flagged = sorted(tid for tid, r in rec.items() if _largest_validation_vpt(r["rows"])["screen_failed"] == 1)
    assert flagged == ["A_L12_c3140_q10_s0", "A_L12_c3140_q10_s1", "A_L12_c3140_q10_s2", "A_L12_c3140_q12_s1"]
    assert direct["A_L12_c3140_q10_s1"][0] == 0.1 and direct["A_L12_c3140_q10_s2"][0] == 0.3
    assert direct["A_L12_c3140_q12_s1"][0] == 1.0
    # 12 latent variables, 12 qubits, input scaling 0.25: mean test VPT 0.566 LT over three seeds
    h = helper[(helper.L == 12) & (helper.q == 12) & (helper.circuit == 3140)]
    assert len(h) == 3 and abs(h.test_vpt_latent_mean.mean() - 0.56640) < 5e-6
    # the means of the helper are those of the stored table, for every latent dimension, number of qubits and scaling
    stored = {(int(x["L"]), int(x["q"]), float(x["s"])): (float(x["vpt"]), int(x["n"]))
              for x in csv.DictReader(open(DATA_ROOT / "analysis" / "input_scale_table.csv"))}
    g = helper.assign(s=helper.circuit.map(SCALE)).groupby(["L", "q", "s"]).test_vpt_latent_mean.agg(["mean", "count"])
    assert len(g) == len(stored) == 47 and int(g["count"].sum()) == N_TEST_S
    for (L, q, s), row in g.iterrows():
        v, n = stored[int(L), int(q), float(s)]
        assert n == row["count"] and abs(round(row["mean"], 3) - v) < 1e-9


@pytest.mark.data("experiments/scale_leak")            # reads the validation records: complete data root only
def test_s_records_follow_the_screening_rule():
    """Test S, within each leak rate: the stored readout is the first of the three Tikhonov parameters with the
    largest validation VPT (ties to the larger one) that passed the stored stability screen; if none passed, it is
    the highest-ranked one and the row is flagged."""
    rec = _records("scale_leak", "A", SCALE)
    assert len(rec) == N_TEST_S
    n_rows = n_flagged = 0
    for tid, r in rec.items():
        tdir = EXP / "scale_leak" / "tasks" / tid
        va = np.load(tdir / "val.npz")
        tr = np.load(tdir / "train.npz", allow_pickle=True)
        leaks, lambdas = [float(v) for v in tr["leaks"]], [float(v) for v in tr["lambdas"]]
        vm, passed = va["vpt"].mean(-1)[0], va["screen_pass"][0]    # (leak rate, Tikhonov parameter)
        assert len(r["rows"]) == len(leaks)
        for k, row in enumerate(r["rows"]):
            top = sorted(range(len(lambdas)), key=lambda b: (-round(float(vm[k, b]), 9), -lambdas[b]))[:3]
            assert {b for b in range(len(lambdas)) if passed[k, b] != -1} == set(top)       # these were screened
            ok = [b for b in top if passed[k, b] == 1]
            b, flag = (ok[0], 0) if ok else (top[0], 1)
            assert (row["leak"], row["lambda"], row["screen_failed"]) == (leaks[k], lambdas[b], flag), (tid, leaks[k])
            assert abs(row["val_vpt_mean"] - float(vm[k, b])) < 1e-12
            n_rows += 1
            n_flagged += flag
    assert (n_rows, n_flagged) == (685, 116)


@pytest.mark.data("analysis", results=True)
def test_stored_input_scale_table():
    """The stored table behind the input-scaling figure: 47 combinations, 137 readouts, and 0.566 LT for 12 latent
    variables, 12 qubits and input scaling 0.25."""
    with open(DATA_ROOT / "analysis" / "input_scale_table.csv") as f:
        t = list(csv.DictReader(f))
    assert len(t) == 47 and sum(int(x["n"]) for x in t) == N_TEST_S
    x = [x for x in t if (int(x["L"]), int(x["q"]), float(x["s"])) == (12, 12, 0.25)]
    assert len(x) == 1 and float(x[0]["vpt"]) == 0.566 and int(x[0]["n"]) == 3
