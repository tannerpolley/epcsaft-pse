"""Verify the installed Engine and the native interfaces needed by the adapters."""

import json
from pathlib import Path

import epcsaft
import epcsaft.pynumero
from epcsaft import Parameters
from epcsaft.idaes import asl_library, check_endpoint
from pyomo.contrib.pynumero.asl import AmplInterface  # type: ignore[import-untyped]

ROOT = Path(__file__).resolve().parents[1]
PIN = json.loads((ROOT / "engine-pin.json").read_text(encoding="utf-8"))
WHEEL = ROOT / PIN["wheel_path"]


def test_engine_provenance() -> None:
    wheel, sha256 = epcsaft.provenance()
    assert isinstance(wheel, Path)
    assert wheel == WHEEL.resolve()
    assert wheel.name == PIN["filename"]
    assert sha256 == PIN["sha256"]
    release = json.loads((wheel.parent / "release.json").read_text(encoding="utf-8"))
    assert (release["commit"], release["wheel"], release["sha256"]) == (
        PIN["commit"],
        PIN["filename"],
        PIN["sha256"],
    )


def test_engine_asl_hooks() -> None:
    assert callable(check_endpoint)
    assert callable(epcsaft.pynumero.EquilibriumPyomoNLP)
    assert asl_library().is_file()
    assert AmplInterface.available(), "PyNumero ASL is unavailable. Run idaes get-extensions."


def test_d1_packet_charge_numbers() -> None:
    packet = "sodium-acetate-butanol-reacting-lle/1"
    packet_root = WHEEL.parent / "data" / "packets"
    species = (
        "water",
        "1-butanol",
        "sodium-cation",
        "acetate-anion",
        "acetic-acid",
        "hydrogen-cation",
        "hydroxide-anion",
    )
    parameters = Parameters.from_packets(packet_root, [(packet, species)])
    assert parameters.component_ids == species
    assert parameters.charge_numbers == (0, 0, 1, -1, 0, 1, -1)
    reactions = packet_root / packet / "parameters" / "reactions.json"
    assert len(json.loads(reactions.read_text(encoding="utf-8"))["reactions"]) == 2
