"""Verify the installed Engine and the native interfaces needed by the adapters."""

import json
import os
import re
import subprocess
import sys
from importlib.metadata import distribution
from pathlib import Path
from typing import Any

import epcsaft
import epcsaft.pynumero
from engine_inputs import packet_root
from epcsaft import Parameters
from epcsaft.idaes import asl_library, check_endpoint
from pyomo.contrib.pynumero.asl import AmplInterface  # type: ignore[import-untyped]

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import engine_pin


def _active_manifest() -> dict[str, dict[str, Any]]:
    if manifest_env := os.environ.get("EPCSAFT_WHEEL_MANIFEST"):
        raw = json.loads(Path(manifest_env).read_text(encoding="utf-8"))
        return engine_pin.validate_manifest(raw)
    pin = engine_pin.load_pin(ROOT / "engine-pin.json", ROOT / "pyproject.toml")
    version = epcsaft.__version__
    assert version in pin["releases"], (
        f"installed Engine {version} is not in engine-pin.json {sorted(pin['releases'])}"
    )
    return engine_pin.validate_manifest(pin["releases"][version]["wheels"])


def test_engine_provenance() -> None:
    assert engine_pin.engine_version_compatible(epcsaft.__version__, ROOT / "pyproject.toml")
    manifest = _active_manifest()
    origin, sha256 = epcsaft.provenance()
    direct = json.loads(distribution("epcsaft").read_text("direct_url.json") or "{}")
    if direct.get("dir_info", {}).get("editable"):
        # The development Engine reports (commit, clean) instead of a wheel digest.
        source = Path(epcsaft.__file__).resolve().parents[2]
        assert direct["url"] == source.as_uri()
        assert sha256 is True
        assert origin == subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip()
        assert asl_library().resolve().is_relative_to(source.parent)
        return
    assert isinstance(sha256, str) and re.fullmatch(r"[0-9a-f]{64}", sha256)
    if isinstance(origin, Path):
        identity = engine_pin.wheel_identity(origin)
        expected_key = f"{epcsaft.__version__}/{engine_pin.host_abi()}/{identity['platform']}"
        release_path = origin.parent / "release.json"
        release_json = (
            json.loads(release_path.read_text(encoding="utf-8"))
            if release_path.is_file()
            else None
        )
        checked = engine_pin.verify_wheel(
            origin,
            manifest,
            expected_key=expected_key,
            release_json=release_json,
            pyproject_path=ROOT / "pyproject.toml",
        )
        assert origin.name == checked["wheel"]
        assert sha256 == checked["sha256"]
        wheels_json = origin.parent / "wheels.json"
        if wheels_json.is_file():
            recorded = json.loads(wheels_json.read_text(encoding="utf-8"))
            assert recorded[expected_key]["sha256"] == sha256
    else:
        assert origin in {f"installed:{epcsaft.__version__}", f"conda:{epcsaft.__version__}"}
        if origin.startswith("conda:"):
            assert any((Path(sys.prefix) / "conda-meta").glob(f"epcsaft-{epcsaft.__version__}-*.json"))


def test_engine_asl_hooks() -> None:
    assert callable(check_endpoint)
    assert callable(epcsaft.pynumero.EquilibriumPyomoNLP)
    assert asl_library().is_file()
    assert AmplInterface.available(), "PyNumero ASL is unavailable. Run idaes get-extensions."


def test_d1_packet_charge_numbers() -> None:
    packet = "sodium-acetate-butanol-reacting-lle/1"
    packets_dir = packet_root()
    species = (
        "water",
        "1-butanol",
        "sodium-cation",
        "acetate-anion",
        "acetic-acid",
        "hydrogen-cation",
        "hydroxide-anion",
    )
    parameters = Parameters.from_packets(packets_dir, [(packet, species)])
    assert parameters.component_ids == species
    assert parameters.charge_numbers == (0, 0, 1, -1, 0, 1, -1)
    reactions = packets_dir / packet / "parameters" / "reactions.json"
    assert len(json.loads(reactions.read_text(encoding="utf-8"))["reactions"]) == 2
