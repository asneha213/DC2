"""Keep source-only tests runnable when archived experiment data are absent.

Data-dependent tests declare their inputs explicitly. Missing files are reported
as skips, not successful regressions. Use --require-data when auditing a complete
archive to turn every missing declared input into a failure.
"""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def pytest_addoption(parser):
    parser.addoption(
        "--require-data", action="store_true",
        help="Fail instead of skipping regressions whose archived inputs are absent.",
    )


def pytest_runtest_setup(item):
    for marker in item.iter_markers("requires_files"):
        missing = [str(path) for path in marker.args if not (ROOT / path).exists()]
        if missing:
            message = "Archived test inputs unavailable: " + ", ".join(missing)
            if item.config.getoption("--require-data"):
                pytest.fail(message)
            pytest.skip(message)
