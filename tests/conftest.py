"""Shared set-up of the tests: import paths, and the marker of the checks that read stored data."""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO / "analysis", REPO / "QESN", REPO):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from pipeline.config import DATA_ROOT  # noqa: E402

from data_state import check_status, data_state  # noqa: E402


def pytest_report_header(config):
    return f"data root: {DATA_ROOT} (state: {data_state(DATA_ROOT)})"


def pytest_configure(config):
    config.addinivalue_line("markers", "data(folder, results=False): the test reads stored data; `folder` is the "
                            "path it reads in the data root, `results` says whether the item `results` of the record suffices")


def pytest_collection_modifyitems(config, items):
    """Skip a data check only when the installation state says that its data are not installed
    (tests/data_state.py). With the complete data root, every data check runs."""
    for item in items:
        m = item.get_closest_marker("data")
        if m is None:
            continue
        run, reason = check_status(DATA_ROOT, *m.args, **m.kwargs)
        if not run:
            item.add_marker(pytest.mark.skip(reason=reason))
