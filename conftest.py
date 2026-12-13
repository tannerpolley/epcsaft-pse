"""Test options and fetched-input discovery for checkout test runs."""

import os
from pathlib import Path

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--fail-on-skip", action="store_true", help="Fail the test run if any test is skipped."
    )


def pytest_configure(config: pytest.Config) -> None:
    if "EPCSAFT_SOURCE_DIR" not in os.environ:
        try:
            import epcsaft
        except ImportError:
            epcsaft = None
        if epcsaft is not None:
            fetched = Path(__file__).resolve().parent / "build" / "engine-wheels" / f"v{epcsaft.__version__}"
            if (fetched / "data" / "packets").is_dir():
                os.environ["EPCSAFT_SOURCE_DIR"] = str(fetched)
    if config.getoption("--fail-on-skip"):
        config.pluginmanager.register(FailOnSkip())


class FailOnSkip:
    def __init__(self) -> None:
        self.skipped = False

    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        self.skipped |= report.skipped

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        # A strict expected failure (the other IDAES target's feature) ran and failed as declared.
        self.skipped |= report.skipped and not hasattr(report, "wasxfail")

    def pytest_sessionfinish(self, session: pytest.Session, exitstatus: int) -> None:
        if not self.skipped:
            return
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if reporter is not None:
            reporter.write_line("--fail-on-skip: skipped tests are failures for this run.")
        if exitstatus in (pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED):
            session.exitstatus = pytest.ExitCode.TESTS_FAILED
