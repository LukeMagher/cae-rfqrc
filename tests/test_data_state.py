"""Installation state of the data root (tests/data_state.py): the rules on temporary data roots with made-up
manifests, and the manifest of the installed data root.

    python -m pytest tests -q
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from data_state import MANIFESTS, check_status, data_state, manifest_problems, present_manifests
from pipeline.config import DATA_ROOT

REPO = Path(__file__).resolve().parents[1]
PAPER, SCALE = "experiments/paper_v2", "experiments/scale_leak"


def _write(root, content, archive, header=None):
    """Create the files ``content`` ({relative path: text}) and the manifest that lists them; ``header`` replaces
    entries of the manifest."""
    for rel, text in content.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    man = {"format": 1, "archive": archive, "n_files": len(content),
           "total_bytes": sum(len(t) for t in content.values()),
           "files": {rel: {"bytes": len(t), "sha256": "0" * 64} for rel, t in content.items()}}
    man.update(header or {})
    (root / MANIFESTS[archive]).write_text(json.dumps(man))


FILES = {f"{PAPER}/config.json": "{}", f"{PAPER}/tasks/A_L10_c140_q4_s0/result.json": "{\"rows\": []}",
         "analysis/input_scale_table.csv": "L,q,s\n"}


def test_no_manifest_a_check_runs_only_if_its_folder_exists(tmp_path):
    assert data_state(tmp_path) == "none" and present_manifests(tmp_path) == []
    for results in (False, True):
        run, reason = check_status(tmp_path, PAPER, results=results)
        assert not run and PAPER in reason
    (tmp_path / PAPER).mkdir(parents=True)
    assert check_status(tmp_path, PAPER) == (True, "")
    assert check_status(tmp_path, PAPER, results=True) == (True, "")
    assert not check_status(tmp_path, SCALE)[0]                      # the other experiment is still absent


def test_results_manifest_skips_the_full_data_checks_only(tmp_path):
    _write(tmp_path, FILES, "results")
    assert data_state(tmp_path) == "results" and present_manifests(tmp_path) == ["results"]
    assert check_status(tmp_path, PAPER, results=True) == (True, "")
    run, reason = check_status(tmp_path, PAPER)                     # the folder exists, but the check needs more
    assert not run and "complete data root" in reason
    assert check_status(tmp_path, SCALE, results=True) == (True, "")  # supported checks are mandatory, folder or not
    assert manifest_problems(tmp_path, "results") == []


def test_full_manifest_makes_every_check_mandatory(tmp_path):
    _write(tmp_path, FILES, "full")
    assert data_state(tmp_path) == "full"
    for folder in (PAPER, SCALE, "experiments/absent"):            # run, never skip, even if the folder is missing
        assert check_status(tmp_path, folder) == (True, "")
        assert check_status(tmp_path, folder, results=True) == (True, "")
    assert manifest_problems(tmp_path, "full") == []
    _write(tmp_path, FILES, "results")                              # both archives extracted: the full one decides
    assert data_state(tmp_path) == "full" and present_manifests(tmp_path) == ["full", "results"]


def test_incomplete_archive_is_reported(tmp_path):
    _write(tmp_path, FILES, "full")
    (tmp_path / PAPER / "config.json").unlink()
    (tmp_path / "analysis/input_scale_table.csv").write_text("L,q,s\n12,12,0.25\n")
    p = manifest_problems(tmp_path, "full")
    assert len(p) == 2
    assert f"missing: {PAPER}/config.json" in p
    assert any(x.startswith("size: analysis/input_scale_table.csv") for x in p)
    assert check_status(tmp_path, PAPER) == (True, "")              # the checks still run, so they fail


@pytest.mark.parametrize("change,message", [
    (dict(archive="results"), "archive 'results', expected 'full'"),
    (dict(format=2), "format 2, expected 1"),
    (dict(n_files=7), "n_files 7"),
    (dict(total_bytes=1), "total_bytes 1"),
    (dict(files={}), "empty file list"),
    (dict(files=None), "no file list"),
])
def test_inconsistent_manifest_is_reported(tmp_path, change, message):
    _write(tmp_path, FILES, "full", header=change)
    assert any(message in x for x in manifest_problems(tmp_path, "full"))


def test_unreadable_manifest_is_reported(tmp_path):
    (tmp_path / MANIFESTS["full"]).write_text("{not json")
    assert data_state(tmp_path) == "full"
    assert "cannot be read" in manifest_problems(tmp_path, "full")[0]


def test_incomplete_full_archive_fails_the_data_checks(tmp_path):
    """End to end: with a data root that announces the full archive and lacks its files, the data checks fail;
    none of them is skipped."""
    _write(tmp_path, FILES, "full")
    (tmp_path / PAPER / "config.json").unlink()
    env = dict(os.environ, CAE_QESN_DATA=str(tmp_path))
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rfs", "-p", "no:cacheprovider",
                        "tests/test_data_state.py::test_installed_archive_matches_its_manifest",
                        "tests/test_selection.py"], cwd=REPO, env=env, capture_output=True, text=True)
    out = r.stdout + r.stderr
    assert r.returncode == 1, out[-3000:]
    assert "SKIPPED" not in out and " skipped" not in out, out[-3000:]
    for name in ("test_installed_archive_matches_its_manifest", "test_selected_matches_the_records_of_test_a",
                 "test_s_selection_matches_table_records_and_reference", "test_s_records_follow_the_screening_rule",
                 "test_stored_input_scale_table"):
        assert f"FAILED tests/test_{'data_state' if 'archive' in name else 'selection'}.py::{name}" in out, out[-3000:]


def test_installed_archive_matches_its_manifest():
    """Every file listed in the manifest of the installed archive exists and has the listed size. The hashes are
    checked by `python pack_data.py verify`."""
    archives = present_manifests(DATA_ROOT)
    if not archives:
        pytest.skip("no manifest in the data root (no data archive installed)")
    for archive in archives:
        problems = manifest_problems(DATA_ROOT, archive)
        assert not problems, (f"{len(problems)} difference(s) between {DATA_ROOT} and {MANIFESTS[archive]} (a file "
                              "that was regenerated with the analysis scripts or the pipeline can change size; "
                              "extract the archive again to restore it):\n  " + "\n  ".join(problems[:20]))
