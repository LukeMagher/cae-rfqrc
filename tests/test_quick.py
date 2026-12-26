"""Quick checks (about 1 minute): the building blocks against independent references, a tiny end-to-end pipeline run in a
temporary data root, and consistency with the stored results.

    python -m pytest tests -q

The checks that read stored data carry the marker ``data`` (tests/conftest.py, tests/data_state.py). With the complete
data root they all run, and a missing file is a failure. With the data record, those that need the complete data
root are skipped. Without data they are skipped.
"""
import json
import os
import subprocess
import sys
from math import comb
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "QESN"), str(REPO)]

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_platform_name", "cpu")

from pipeline.config import DATA_ROOT, experiment_hash, load_config  # noqa: E402


@pytest.mark.parametrize("config,q", [(110, 4), (130, 5), (140, 4), (140, 6), (200, 4), (201, 5), (202, 4)])
def test_fast_simulator_matches_qiskit(config, q):
    """The JAX executor used everywhere reproduces the probabilities of qiskit.quantum_info.Statevector and of the
    Qiskit Aer statevector simulator for the same Qiskit circuit."""
    from QRC.fast_sim import make_probs_fn
    from QRC.unitary import DEFAULT_LAYERS, generate_alpha, qiskit_probs, reservoir_angles, reservoir_circuit
    L = 8
    layers = DEFAULT_LAYERS[config]
    alpha = generate_alpha(config, q, layers, L, seed=3)
    u = np.random.default_rng(0).uniform(0, 1, L)
    p_fast = np.asarray(make_probs_fn(q, config, layers)(alpha, u))
    qc = reservoir_circuit(L, q, config, layers)
    theta = np.asarray(reservoir_angles(u, alpha, q, config, layers))
    p_ref = qiskit_probs(qc, theta)
    assert p_fast.shape == (2 ** q,)
    np.testing.assert_allclose(p_fast, p_ref, atol=1e-12)
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import transpile
    bound = qc.assign_parameters({p: theta[p.index] for p in qc.parameters}).reverse_bits()
    bound.save_statevector()
    sim = aer.AerSimulator(method="statevector", precision="double")
    sv = np.asarray(sim.run(transpile(bound, sim)).result().get_statevector())
    np.testing.assert_allclose(p_fast, np.abs(sv) ** 2, atol=1e-12)


def test_input_scaled_c14_is_c14_on_scaled_input():
    """Config 3141 (s = 1.5) = config 140 with the same block angles on 1.5 u."""
    from QRC.fast_sim import make_probs_fn
    from QRC.unitary import generate_alpha
    q, L = 5, 10
    u = np.random.default_rng(1).uniform(0, 1, L)
    a141, a140 = generate_alpha(3141, q, None, L, seed=2), generate_alpha(140, q, 4, L, seed=2)
    np.testing.assert_array_equal(a141, a140)
    np.testing.assert_allclose(make_probs_fn(q, 3141, 4)(a141, u), make_probs_fn(q, 140, 4)(a140, 1.5 * u), atol=1e-13)


def test_legendre_features():
    from numpy.polynomial import legendre as Lg
    from QRC import archs
    L, n = 4, 3
    u = np.random.default_rng(2).uniform(0, 1, L)
    f = np.asarray(archs.make_features_fn(0, 3200 + n)(None, u))
    assert f.shape == (comb(L + n, n),) == (archs.n_features(3200 + n, 10, L),)
    E = archs._legendre_exponents(L, n)
    P = np.stack([Lg.legval(2 * u - 1, np.eye(n + 1)[k]) for k in range(n + 1)], -1)
    np.testing.assert_allclose(f, np.prod(P[np.arange(L)[None, :], E], axis=1), atol=1e-13)


def test_streamed_ridge_matches_dense_solution():
    """Streamed normal equations over two segments = ridge on the materialised leaky states."""
    from QRC.qrc_SGD_new import QuantumReservoirNetwork
    q, L, leak, beta = 4, 3, 0.3, 1e-6
    qesn = QuantumReservoirNetwork(1.0, leak, 1, beta, 0, 1, q, 2 ** q, L, 140, device="cpu", seq_device="cpu")
    alpha = qesn.generate_alpha(0)
    rng = np.random.default_rng(3)
    segs = []
    for _ in range(2):
        Z = rng.uniform(0, 1, (60, L))
        segs.append((Z[:10], Z[10:-1], Z[11:]))
    res = qesn.train_segments(segs, alpha, leak_rates=[leak], betas=[beta], verbose=False)
    X, Y = [], []
    for U_w, U_t, Y_t in segs:
        x0 = qesn.run_washout(alpha, U_w)
        _, S = qesn._open_loop(U_t, x0, alpha, [leak], return_states=True)
        X.append(S[:, 0])
        Y.append(Y_t)
    X, Y = np.vstack(X), np.vstack(Y)
    W = np.linalg.solve(X.T @ X + beta * np.eye(2 ** q), X.T @ Y)
    np.testing.assert_allclose(res.W[0, 0, 0], W, rtol=1e-6, atol=1e-9)


def test_ks_solver_batch_and_conserved_mean():
    from Kuramoto_Sivashinsky.solver.KS_solver_currentBest import KS
    ks = KS(L=22.0, N=64, dt=0.25, seed=0)
    rng = np.random.default_rng(4)
    U = 0.1 * rng.standard_normal((3, 64)) + 0.02
    out = ks.evolve_batch(U, 40)
    np.testing.assert_allclose(out[1], ks.evolve_batch(U[1:2], 40)[0], atol=1e-13)
    np.testing.assert_allclose(out.mean(1), U.mean(1), atol=1e-12)
    assert np.all(np.isfinite(out))


def test_lyapunov_history_matches_the_solver():
    """pipeline.lyapunov.ks_lyapunov_history keeps the logarithms of every step of KS.compute_lyapunov_exponents: the
    exponents are bit-identical, and the state of the solver is not modified."""
    from Kuramoto_Sivashinsky.solver.KS_solver_currentBest import KS
    from pipeline.lyapunov import ks_lyapunov_history
    for m, tau, T, n in [(4, 50.0, 2.0, 40), (6, 20.0, 5.0, 25)]:
        ks = KS(L=22.0, N=64, dt=0.25, seed=0)
        u0 = ks.u.copy()
        logs = ks_lyapunov_history(ks, m=m, tau=tau, T=T, n_steps=n, epsilon=1e-5, seed=1)
        assert logs.shape == (n, m) and np.array_equal(ks.u, u0)
        les = ks.compute_lyapunov_exponents(m=m, tau=tau, T=T, N=n, epsilon=1e-5, verbose=False, seed=1)
        total = np.zeros(m)
        for step in logs:                                         # the solver adds the logarithms step by step
            total += step
        assert np.array_equal(total / (n * T), les)


def test_autoencoders_load_and_round_trip_shapes():
    import torch
    from CAE.neuralnetwork.encoding import decode, encode, load_cae
    cfg = load_config(REPO / "pipeline/configs/paper.yaml")
    U = np.random.default_rng(5).standard_normal((3, 512)).astype(np.float32)
    for L, path in cfg["cae_weights"].items():
        cae = load_cae(REPO / path, L, torch.device("cpu"))
        Z = encode(cae, U, scale=3.0)
        assert Z.shape == (3, L)
        assert decode(cae, Z).shape == (3, 1, 512)


def test_tiny_pipeline_end_to_end(tmp_path):
    """prepare + stage A + gated report on toy sizes, written under a temporary data root."""
    env = dict(os.environ, CAE_QESN_DATA=str(tmp_path), XLA_PYTHON_CLIENT_PREALLOCATE="false")
    for args in (["prepare"], ["run", "--stage", "A"]):
        r = subprocess.run([sys.executable, "-m", "pipeline", *args, "--config", "tests/tiny.yaml"], cwd=REPO, env=env,
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    exp = tmp_path / "experiments" / "tiny"
    rows = json.loads((exp / "tasks" / "A_L10_c140_q4_s0" / "result.json").read_text())["rows"]
    assert len(rows) == 2 and all(np.isfinite(r["test_vpt_latent_mean"]) for r in rows)
    assert (exp / "summary" / "gated" / "readouts.csv").exists()
    assert len(list((tmp_path / "cache").glob("pipeline_data_*/latent10_*/z_test.npy"))) == 1


@pytest.mark.parametrize("name,exp", [
    pytest.param("paper", "paper_v2", marks=pytest.mark.data("experiments/paper_v2", results=True)),
    pytest.param("scale_leak", "scale_leak", marks=pytest.mark.data("experiments/scale_leak", results=True)),
])
def test_configs_match_the_stored_experiments(name, exp):
    """The config reproduces the hash frozen in the stored experiment and points at the stored data cache."""
    from pipeline.data import DataStore
    cfg = load_config(REPO / f"pipeline/configs/{name}.yaml")
    assert experiment_hash(cfg) == json.loads((DATA_ROOT / "experiments" / exp / "config.json").read_text())["hash"]
    assert DataStore(cfg).root.exists()


@pytest.mark.data("experiments/paper_v2")              # reads the files of the task: complete data root only
def test_stored_readout_reproduces_its_vpt(tmp_path):
    """Re-running the showcase readout (experiment B, L10 C14 q13) on test window 19 gives its stored VPT."""
    for d in ("cache", "experiments"):
        (tmp_path / d).symlink_to(DATA_ROOT / d)
    env = dict(os.environ, CAE_QESN_DATA=str(tmp_path), XLA_PYTHON_CLIENT_PREALLOCATE="false")
    r = subprocess.run([sys.executable, "analysis/forecast_best.py", "--window", "19"], cwd=REPO, env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    z = np.load(tmp_path / "analysis" / "forecast_best.npz")
    err = np.sqrt(np.mean((z["Yh"] - z["Y"]) ** 2, axis=1)) / float(z["sigma"])
    vpt = np.argmax(err > 0.5) / float(z["n_lyap"])
    assert abs(vpt - float(z["vpt_stored"])) < 1e-4          # stored rounded to 4 decimals
