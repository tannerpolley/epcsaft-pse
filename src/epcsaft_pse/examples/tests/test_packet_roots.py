"""Examples import and locate packets without a local Engine wheel or checkout."""

import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import epcsaft as engine
import pytest

from epcsaft_pse.examples import _salt_inputs
from epcsaft_pse.examples._salt_inputs import engine_source_root, packet_root

ENV = ("EPCSAFT_PACKETS_DIR", "EPCSAFT_SOURCE_DIR")


@pytest.fixture
def clean(monkeypatch: pytest.MonkeyPatch) -> Iterator[pytest.MonkeyPatch]:
    for name in ENV:
        monkeypatch.delenv(name, raising=False)
    _salt_inputs._local_wheel_dir.cache_clear()
    yield monkeypatch
    _salt_inputs._local_wheel_dir.cache_clear()


def test_examples_import_without_provenance() -> None:
    # A PyPI or conda Engine reports a string identity; import must not depend on it.
    code = """
import importlib, pkgutil
import epcsaft

def refuse():
    raise AssertionError("epcsaft.provenance() called at import")

epcsaft.provenance = refuse
import epcsaft_pse.examples as examples
for module in pkgutil.walk_packages(examples.__path__, examples.__name__ + "."):
    importlib.import_module(module.name)
"""
    env = {k: v for k, v in os.environ.items() if k not in ENV}
    result = subprocess.run([sys.executable, "-c", code], check=False, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_local_wheel_pin(clean: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / "data" / "packets").mkdir(parents=True)
    wheel = tmp_path / "epcsaft-0.2.2.whl"
    clean.setattr(engine, "provenance", lambda: (wheel, "0" * 64))
    assert engine_source_root() == tmp_path
    assert packet_root() == tmp_path / "data" / "packets"


def test_bare_local_wheel_falls_back_to_installed_packets(
    clean: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    wheel = tmp_path / "epcsaft-0.2.2.whl"
    clean.setattr(engine, "provenance", lambda: (wheel, "0" * 64))
    assert packet_root() == engine.installed_packet_root()
    with pytest.raises(FileNotFoundError, match="EPCSAFT_SOURCE_DIR"):
        engine_source_root()


def test_installed_engine(clean: pytest.MonkeyPatch, tmp_path: Path) -> None:
    clean.setattr(engine, "provenance", lambda: ("installed:0.2.2", "0" * 64))
    assert packet_root() == engine.installed_packet_root()
    with pytest.raises(FileNotFoundError, match="EPCSAFT_SOURCE_DIR"):
        engine_source_root()
    clean.setenv("EPCSAFT_SOURCE_DIR", str(tmp_path))
    assert engine_source_root() == tmp_path
    assert packet_root() == tmp_path / "data" / "packets"
    clean.setenv("EPCSAFT_PACKETS_DIR", str(tmp_path / "packets"))
    assert packet_root() == tmp_path / "packets"
