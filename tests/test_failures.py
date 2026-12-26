"""Exit status of failed computations: pipeline/run_local.sh and the command line `python -m pipeline`.

A failed run, a failed gated report or a failed long-term re-run must give a non-zero exit status, and the status
printed by run_local.sh after the last attempt must not replace it. No simulation is launched here: run_local.sh is
run with a stand-in for the Python interpreter, and the stages of the command line are replaced by stubs.

    python -m pytest tests -q
"""
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
RUN_LOCAL = REPO / "pipeline" / "run_local.sh"
TINY = str(REPO / "tests" / "tiny.yaml")

# Stand-in for the interpreter: records its arguments; `-m pipeline run` exits with the next code of the file
# `codes` (the last one once the file is exhausted), `-m pipeline status` with the content of `status_code`.
STUB_PYTHON = """#!/bin/sh
d=$(dirname "$0")
echo "$*" >> "$d/calls"
case "$3" in
    run) n=$(grep -c '^-m pipeline run ' "$d/calls")
         code=$(sed -n "${n}p" "$d/codes")
         [ -n "$code" ] || code=$(tail -n 1 "$d/codes")
         exit "$code" ;;
    status) echo "{'total': 1, 'done': 0, 'failed': 1}"
            exit "$(cat "$d/status_code")" ;;
esac
exit 99
"""
STUB_SLEEP = """#!/bin/sh
echo "$1" >> "$(dirname "$0")/sleeps"
"""


def _run_local(tmp_path, codes, max_restarts, status_code=0, args=("some.yaml", "A", "--workers", "1")):
    """Run pipeline/run_local.sh with the stand-ins; returns (exit status, run calls, status calls, sleeps, output)."""
    if shutil.which("bash") is None:
        pytest.skip("bash is not installed")
    for name, text in (("python", STUB_PYTHON), ("sleep", STUB_SLEEP)):
        f = tmp_path / name
        f.write_text(text)
        f.chmod(f.stat().st_mode | stat.S_IXUSR)
    (tmp_path / "codes").write_text("".join(f"{c}\n" for c in codes))
    (tmp_path / "status_code").write_text(f"{status_code}\n")
    env = dict(os.environ, PYTHON=str(tmp_path / "python"), MAX_RESTARTS=str(max_restarts),
               PATH=f"{tmp_path}{os.pathsep}{os.environ.get('PATH', '')}")
    r = subprocess.run([str(RUN_LOCAL), *args], env=env, capture_output=True, text=True, timeout=60)
    calls = (tmp_path / "calls").read_text().splitlines() if (tmp_path / "calls").exists() else []
    sleeps = (tmp_path / "sleeps").read_text().split() if (tmp_path / "sleeps").exists() else []
    runs = [c for c in calls if c.startswith("-m pipeline run ")]
    status = [c for c in calls if c.startswith("-m pipeline status ")]
    assert len(runs) + len(status) == len(calls)
    return r.returncode, runs, status, sleeps, r.stdout + r.stderr


def test_run_local_is_executable():
    assert os.access(RUN_LOCAL, os.X_OK), "pipeline/run_local.sh must be executable (the README calls it directly)"


def test_run_local_returns_the_last_failure_after_exhausted_retries(tmp_path):
    code, runs, status, sleeps, out = _run_local(tmp_path, codes=[7, 9, 3], max_restarts=3)
    assert code == 3, out                                          # not the zero of the status command
    assert len(runs) == 3 and sleeps == ["30", "30"]              # no wait after the last attempt
    assert len(status) == 1 and "'failed': 1" in out               # the status is still printed
    assert runs[0] == "-m pipeline run --config some.yaml --stage A --workers 1"
    assert status[0] == "-m pipeline status --config some.yaml --stage A --workers 1"


def test_run_local_returns_zero_after_a_successful_restart(tmp_path):
    code, runs, status, sleeps, out = _run_local(tmp_path, codes=[1, 134, 0], max_restarts=20)
    assert code == 0, out
    assert len(runs) == 3 and sleeps == ["30", "30"] and len(status) == 1


def test_run_local_first_run_succeeds(tmp_path):
    code, runs, status, sleeps, out = _run_local(tmp_path, codes=[0], max_restarts=20)
    assert code == 0, out
    assert len(runs) == 1 and sleeps == [] and len(status) == 1


def test_run_local_single_attempt_fails(tmp_path):
    code, runs, status, sleeps, out = _run_local(tmp_path, codes=[5], max_restarts=1)
    assert code == 5, out
    assert len(runs) == 1 and sleeps == [] and len(status) == 1


def test_run_local_failed_run_is_not_masked_by_a_failed_status_either(tmp_path):
    code, runs, status, sleeps, out = _run_local(tmp_path, codes=[4], max_restarts=2, status_code=1)
    assert code == 4, out


def test_run_local_rejects_an_invalid_number_of_attempts(tmp_path):
    code, runs, status, sleeps, out = _run_local(tmp_path, codes=[0], max_restarts="many")
    assert code == 2 and "MAX_RESTARTS" in out and runs == [] and status == []


def test_run_local_without_arguments_fails(tmp_path):
    code, runs, status, sleeps, out = _run_local(tmp_path, codes=[0], max_restarts=1, args=())
    assert code != 0 and "usage" in out and runs == [] and status == []


# ------------------------------------------------------------------------------- python -m pipeline
@pytest.fixture
def cli(tmp_path, monkeypatch):
    """`python -m pipeline` in this process, writing under a temporary data root; returns its exit status."""
    import pipeline.config
    import pipeline.__main__ as cli_module
    monkeypatch.setattr(pipeline.config, "DATA_ROOT", tmp_path)

    def call(*args):
        try:
            cli_module.main([*args, "--config", TINY])
        except SystemExit as e:
            return 0 if e.code is None else e.code
        return 0
    return call


def _boom(*a, **k):
    raise RuntimeError("stage failed on purpose")


def test_run_with_failed_gated_report_exits_non_zero(cli, monkeypatch, tmp_path, capsys):
    import pipeline.gated
    import pipeline.runner
    monkeypatch.setattr(pipeline.runner.TaskRunner, "run", lambda self, task, stale_hours=24.0: "done")
    monkeypatch.setattr(pipeline.gated, "gated_report", _boom)
    assert cli("run", "--stage", "A") == 1
    out = capsys.readouterr().out
    assert "gated report failed" in out and "stage failed on purpose" in out      # logged, then reported
    assert (tmp_path / "experiments" / "tiny" / "config.json").exists()           # ran in the temporary root


def test_run_without_gated_report_ignores_it(cli, monkeypatch):
    import pipeline.gated
    import pipeline.runner
    monkeypatch.setattr(pipeline.runner.TaskRunner, "run", lambda self, task, stale_hours=24.0: "done")
    monkeypatch.setattr(pipeline.gated, "gated_report", _boom)
    assert cli("run", "--stage", "A", "--no-gated") == 0                          # the user disabled the report


def test_run_succeeds_when_tasks_and_gated_report_succeed(cli, monkeypatch):
    import pipeline.gated
    import pipeline.runner
    monkeypatch.setattr(pipeline.runner.TaskRunner, "run", lambda self, task, stale_hours=24.0: "ran")
    monkeypatch.setattr(pipeline.gated, "gated_report", lambda exp, store: None)
    assert cli("run", "--stage", "A") == 0


@pytest.mark.parametrize("gated", [_boom, lambda exp, store: None])
def test_run_with_failed_task_exits_non_zero(cli, monkeypatch, capsys, gated):
    import pipeline.gated
    import pipeline.runner
    monkeypatch.setattr(pipeline.runner.TaskRunner, "run", lambda self, task, stale_hours=24.0: "failed")
    monkeypatch.setattr(pipeline.gated, "gated_report", gated)
    assert cli("run", "--stage", "A") == 1
    assert "1 task(s) failed" in capsys.readouterr().out


def test_gated_command_propagates_its_failure(cli, monkeypatch):
    import pipeline.gated
    monkeypatch.setattr(pipeline.gated, "gated_report", _boom)
    with pytest.raises(RuntimeError, match="stage failed on purpose"):            # uncaught: non-zero exit status
        cli("gated")


def test_longterm_with_failed_rerun_exits_non_zero(cli, monkeypatch, tmp_path, capsys):
    import pipeline.longterm
    done = []

    def rerun(tdir, *a, **k):
        if tdir.name.endswith("_s0"):
            raise RuntimeError("stage failed on purpose")
        done.append(tdir.name)

    dirs = [tmp_path / "A_L10_c140_q4_s0", tmp_path / "A_L10_c140_q4_s1"]
    monkeypatch.setattr(pipeline.longterm, "task_dirs", lambda *a, **k: list(dirs))
    monkeypatch.setattr(pipeline.longterm, "rerun_task", rerun)
    assert cli("longterm", "--stage", "all") == 1
    assert done == ["A_L10_c140_q4_s1"]                                           # the other tasks are still re-run
    assert "A_L10_c140_q4_s0: longterm FAILED" in capsys.readouterr().out
    monkeypatch.setattr(pipeline.longterm, "rerun_task", lambda tdir, *a, **k: "ran")
    assert cli("longterm", "--stage", "all") == 0
