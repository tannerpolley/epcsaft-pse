"""Check the PrOMMiS a2d8904 reference record (epcsaft-pse#5 S1) against the pinned Engine."""

import hashlib
import json
import sys
from copy import deepcopy
from importlib.metadata import distribution
from pathlib import Path
from typing import Any

import epcsaft
import pytest
from epcsaft import equilibrium as eq
from epcsaft.examples.li_bicarbonate.model import case
from epcsaft.idaes import asl_library

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import engine_pin

PIN = engine_pin.load_pin(ROOT / "engine-pin.json", ROOT / "pyproject.toml")
REPLAY = PIN["historical_replay"]
REF = json.loads(
    (ROOT / "tests/data/prommis_a2d8904_reference.json").read_text(encoding="utf-8")
)
RTOL = 1e-8
ATOL_PER_FEED = 1e-10
WATER_KG_MOL = REF["definitions"]["nonsx_546"]["water_molar_mass_kg_mol"]
PROMMIS_COMMIT = "a2d89044ef9902a49910608810cefff0399b18b7"
CARBONATION_FIT_SHA256 = (
    "a030e64b658edb5fb0ded5f51e007763a3a81198bb8e665b512fd1e5f15aadef"
)
ENGINE_0_2_1_ASL_SHA256 = (
    "cc0566688e71fb5faec2214dd0acfcf9885249828f19e67e835a818bcca8e585"
)
# Native library shared by all three SHA-256-verified 0.2.2 wheels. Index
# installs report a RECORD digest, which varies with the installer.
REPLAY_NATIVE_SHA256 = "047f9dd31a9d66d796696a259988d17788dc87ab6bfc85841203af8e4a3f33dc"
INTENSIVE_KEYS = frozenset(
    {
        "T_K",
        "P_Pa",
        "dens_mol_liq_mol_m3",
        "molar_densities_mol_m3",
        "vol_mol_liq_cm3_mol",
        "liquid_volume_m3",
        "nacl_mol_kg",
        "mother_li_mol_kg",
        "solid_mol_kg",
        "ge_li2co3_mol_kg",
        "li_mol_kg",
        "c_mol_kg",
        "anchor_nacl_mol_kg",
        "cake_draw_fraction",
        "Na_ppm",
        "overall_pct",
        "purity_pct",
        "total_usd_t",
        "concentrate_li_mol_kg",
        "mother_return_fraction",
    }
)


def _assert_within_parity(
    actual: float, expected: float, *, atol: float = 0.0, label: str = ""
) -> None:
    """Enforce Design Revision v3 exact-zero and additive parity: |a - b| <= rtol * |b| + atol."""
    if actual == 0.0 or expected == 0.0:
        assert actual == expected, (
            f"exact-zero branch violated for {label}: actual={actual!r}, expected={expected!r}"
        )
        return
    diff = abs(actual - expected)
    limit = RTOL * abs(expected) + atol
    assert diff <= limit, (
        f"parity failed for {label}: actual={actual!r}, expected={expected!r}, "
        f"|a-b|={diff:.3e} > rtol*|b|+atol={limit:.3e} (atol={atol:.3e})"
    )


def _walk_paired_numbers(
    a: Any,
    b: Any,
    *,
    path: tuple[str, ...] = (),
    feed_total: float = 0.0,
) -> int:
    """Compare all paired numeric leaves in two parallel record subtrees."""
    assert type(a) is type(b), f"type mismatch at {'.'.join(path)}: {type(a)} vs {type(b)}"
    if isinstance(a, dict):
        assert a.keys() == b.keys(), f"key mismatch at {'.'.join(path)}"
        count = 0
        for key in a:
            local_feed = feed_total
            if isinstance(a[key], dict) and isinstance(a[key].get("feed_total"), (int, float)):
                local_feed = float(a[key]["feed_total"])
            count += _walk_paired_numbers(
                a[key], b[key], path=(*path, str(key)), feed_total=local_feed
            )
        return count
    if isinstance(a, list):
        assert len(a) == len(b), f"length mismatch at {'.'.join(path)}"
        return sum(
            _walk_paired_numbers(x, y, path=(*path, str(i)), feed_total=feed_total)
            for i, (x, y) in enumerate(zip(a, b, strict=True))
        )
    if isinstance(a, bool):
        assert a == b, f"bool mismatch at {'.'.join(path)}"
        return 0
    if isinstance(a, (int, float)):
        is_intensive = any(part in INTENSIVE_KEYS for part in path)
        atol = 0.0 if is_intensive else ATOL_PER_FEED * feed_total
        _assert_within_parity(float(a), float(b), atol=atol, label=".".join(path))
        return 1
    if isinstance(a, str) and path[-1:] == ("message",):
        assert a.startswith("converged:") and b.startswith("converged:"), (
            f"non-converged diagnostic at {'.'.join(path)}: {a!r} vs {b!r}"
        )
        return 0
    assert a == b, f"value mismatch at {'.'.join(path)}: {a!r} vs {b!r}"
    return 0


def _check_provenance(ref: dict[str, Any]) -> None:
    engine_022 = ref["engines"]["0.2.2"]
    assert engine_pin.engine_version_compatible(epcsaft.__version__, ROOT / "pyproject.toml")
    assert (
        engine_022["version"],
        engine_022["tag"],
        engine_022["commit"],
        engine_022["wheel"],
        engine_022["wheel_sha256"],
        engine_022["asl_library_sha256"],
    ) == (
        REPLAY["version"],
        REPLAY["tag"],
        REPLAY["commit"],
        REPLAY["wheel"],
        REPLAY["sha256"],
        REPLAY["asl_library_sha256"],
    )
    asl_path = asl_library()
    assert asl_path.is_file()
    origin, origin_sha256 = epcsaft.provenance()
    wheels = PIN["releases"]["0.2.2"]["wheels"]
    historical = any(origin_sha256 == row["sha256"] for row in wheels.values())
    if origin == "installed:0.2.2":
        metadata = (distribution("epcsaft").read_text("WHEEL") or "").splitlines()
        native = asl_path.with_name("libepcsaft_native.so")
        historical = (
            any(f"Tag: {tag}" in metadata for row in wheels.values() for tag in row["tags"])
            and native.is_file()
            and hashlib.sha256(native.read_bytes()).hexdigest() == REPLAY_NATIVE_SHA256
        )
    if historical and getattr(epcsaft._core, "__backend__", "cpp") == "cpp":
        installed_asl_sha256 = hashlib.sha256(asl_path.read_bytes()).hexdigest()
        assert engine_022["asl_library_sha256"] == installed_asl_sha256
    assert ref["engines"]["0.2.1"]["asl_library_sha256"] == ENGINE_0_2_1_ASL_SHA256
    assert ref["prommis"]["commit"] == PROMMIS_COMMIT
    assert ref["prommis"]["carbonation_fit"]["sha256"] == CARBONATION_FIT_SHA256
    assert ref["parity_rule"]["rtol"] == RTOL
    assert ref["parity_rule"]["atol_per_unit_feed"] == ATOL_PER_FEED
    nonsx = ref["definitions"]["nonsx_546"]
    assert nonsx["test"].endswith(
        "tests/test_material_finishing.py::test_nonsx_liquor_to_cake"
    )
    assert nonsx["lines"] == "86-140"
    for target in ref["prommis_tests_under_0_2_2"].values():
        assert (
            target["tests"][
                "tests/test_material_finishing.py::test_nonsx_liquor_to_cake[0.8]"
            ]
            == "PASSED"
        )
        assert (
            target["tests"][
                "tests/test_material_finishing.py::test_nonsx_liquor_to_cake[1.0]"
            ]
            == "PASSED"
        )
        assert "FAILED" not in target["tests"].values()


def _check_recorded_parity(ref: dict[str, Any]) -> None:
    res_022 = ref["results"]["0.2.2"]
    res_021 = ref["results"]["0.2.1"]
    assert all(row["within_parity"] for row in ref["parity_0_2_2_vs_0_2_1"].values())

    # Reference carbonation grids (intensive mol/kg values, atol = 0) and carbonation return
    checked = _walk_paired_numbers(
        res_022["reference"]["carbonation"],
        res_021["reference"]["carbonation"],
        path=("reference", "carbonation"),
        feed_total=0.0,
    )
    assert checked >= 36
    _walk_paired_numbers(
        res_022["reference"]["carbonation_return"],
        res_021["reference"]["carbonation_return"],
        path=("reference", "carbonation_return"),
        feed_total=1.0,
    )
    # Electrolyte flash anchors and native test point (each entry carries its own feed_total)
    _walk_paired_numbers(
        res_022["reference"]["electrolyte_flash"],
        res_021["reference"]["electrolyte_flash"],
        path=("reference", "electrolyte_flash"),
    )
    # #546 non-SX and live carbonation-return fixtures on both IDAES targets
    for idaes in ("idaes-2.13.0", "idaes-ebea0f54"):
        for target in ("0.8", "1.0"):
            case_022 = res_022["fixtures"][idaes]["nonsx"][target]
            case_021 = res_021["fixtures"][idaes]["nonsx"][target]
            inputs = case_022["inputs"]
            feed_total = (
                sum(inputs["liquor_after_neutralization_mol_h"].values())
                + inputs["concentrate_water_kg_h"] / WATER_KG_MOL
            )
            _walk_paired_numbers(
                case_022,
                case_021,
                path=("fixtures", idaes, "nonsx", target),
                feed_total=feed_total,
            )
        live_022 = res_022["fixtures"][idaes]["carbonation_return_live"]
        live_021 = res_021["fixtures"][idaes]["carbonation_return_live"]
        conc_per_l = sum(live_022["inputs"]["concentrate_mol_per_raw_l"].values())
        _walk_paired_numbers(
            live_022["inputs"],
            live_021["inputs"],
            path=("fixtures", idaes, "carbonation_return_live", "inputs"),
            feed_total=conc_per_l,
        )
        _walk_paired_numbers(
            live_022["outputs"],
            live_021["outputs"],
            path=("fixtures", idaes, "carbonation_return_live", "outputs"),
            feed_total=conc_per_l * float(live_022["inputs"]["raw_l_h"]),
        )


def _check_flash_anchor(flash: dict[str, Any]) -> None:
    options = {
        "interaction": REF["definitions"]["electrolyte_flash"]["K_FIT"],
        "nacl": 0.025,
        "kcl": 0.0002,
        "extended_temperature": True,
    }
    # PrOMMiS finishing.flashes() builds the mixture from the cold case for both flashes.
    engine, _ = case(293.15, 5e5, **options)
    _, problem = case(flash["T_K"], flash["P_Pa"], **options)
    result = eq.solve_equilibrium(engine, problem)
    expected = flash["direct_engine_solve_at_anchor"]
    atol = ATOL_PER_FEED * float(flash["feed_total"])
    ids = engine.component_ids
    for p, phase in enumerate(("Liq", "Vap")):
        fractions = result.phase_mole_fractions(p)
        for i, j in enumerate(ids):
            want = float(expected["phase_component_mol"][f"{phase}|{j}"])
            _assert_within_parity(
                float(result.amounts[p] * fractions[i]),
                want,
                atol=atol,
                label=f"{phase}|{j}",
            )
        _assert_within_parity(
            float(result.molar_densities[p]),
            float(expected["molar_densities_mol_m3"][p]),
            atol=0.0,
            label=f"molar_densities[{p}]",
        )
    _assert_within_parity(
        float(result.molar_densities[0]),
        float(flash["dens_mol_liq_mol_m3"]),
        atol=0.0,
        label="dens_mol_liq_mol_m3",
    )
    assert len(result.solid_amounts) == len(expected["solid_amounts_mol"])
    for idx, (got, want) in enumerate(
        zip(result.solid_amounts, expected["solid_amounts_mol"], strict=True)
    ):
        _assert_within_parity(
            float(got), float(want), atol=atol, label=f"solid_amounts[{idx}]"
        )


def test_record_provenance() -> None:
    _check_provenance(REF)


def test_recorded_parity_recomputed_from_paired_values() -> None:
    _check_recorded_parity(REF)


def test_provenance_and_parity_negative_controls() -> None:
    bad_commit = deepcopy(REF)
    bad_commit["prommis"]["commit"] = "a2d8904deadbeef0000000000000000000000000"
    with pytest.raises(AssertionError):
        _check_provenance(bad_commit)

    bad_fit = deepcopy(REF)
    bad_fit["prommis"]["carbonation_fit"]["sha256"] = "0" * 64
    with pytest.raises(AssertionError):
        _check_provenance(bad_fit)

    bad_asl = deepcopy(REF)
    bad_asl["engines"]["0.2.2"]["asl_library_sha256"] = "0" * 64
    with pytest.raises(AssertionError):
        _check_provenance(bad_asl)

    bad_asl_021 = deepcopy(REF)
    bad_asl_021["engines"]["0.2.1"]["asl_library_sha256"] = "0" * 64
    with pytest.raises(AssertionError):
        _check_provenance(bad_asl_021)

    bad_rtol = deepcopy(REF)
    bad_rtol["parity_rule"]["rtol"] = 2e-8
    with pytest.raises(AssertionError):
        _check_provenance(bad_rtol)

    bad_carb = deepcopy(REF)
    bad_carb["results"]["0.2.1"]["reference"]["carbonation"]["reference_feed"][
        "anchor_1_mol_kg"
    ]["0.0"] = 1000.0
    with pytest.raises(AssertionError):
        _check_recorded_parity(bad_carb)

    bad_zero = deepcopy(REF)
    nf_flows = bad_zero["results"]["0.2.2"]["reference"]["electrolyte_flash"][
        "native_flash_test_point"
    ]["flow_mol_phase_comp"]
    assert nf_flows["Vap|lithium"] == 0.0
    nf_flows["Vap|lithium"] = 5e-9
    with pytest.raises(AssertionError, match="exact-zero"):
        _check_recorded_parity(bad_zero)

    bad_dens = deepcopy(REF)
    bad_dens["results"]["0.2.2"]["reference"]["electrolyte_flash"]["bicarbonation"][
        "dens_mol_liq_mol_m3"
    ] *= 0.5
    with pytest.raises(AssertionError):
        _check_recorded_parity(bad_dens)


@pytest.mark.parametrize("idaes", ["idaes-2.13.0", "idaes-ebea0f54"])
@pytest.mark.parametrize("target", ["0.8", "1.0"])
def test_nonsx_fixture_balances(idaes: str, target: str) -> None:
    # The #546 fixture's own element balances (test_material_finishing.py:115-137).
    out = REF["results"]["0.2.2"]["fixtures"][idaes]["nonsx"][target]["outputs"]
    crystals, soda, gross = (
        out["product_crystals_li2co3_mol_h"],
        out["soda_na2co3_mol_h"],
        out["gross_mother_mol_h"],
    )
    kg_water = 6000 / float(target)
    approx = pytest.approx
    assert gross["Li"] + 2 * crystals == approx(6000)
    assert gross["Na"] == approx(10000 + 2 * soda)
    assert gross["C"] + crystals == approx(soda)
    assert gross["Cl"] == approx(16000)
    assert gross["H2O"] * WATER_KG_MOL == approx(kg_water)
    assert out["nacl_mol_kg"] == approx(16000 / kg_water)
    draw = out["cake_draw_fraction"]
    for e, n in gross.items():
        assert out["cake_liquor_mol_h"][e] == approx(draw * n)
        assert out["receiver_mol_h"][e] == approx(0.25 * (1 - draw) * n)
        assert out["purged_mol_h"][e] == approx(0.75 * (1 - draw) * n)


@pytest.mark.parametrize("name", ["bicarbonation", "decarbonation"])
def test_flash_anchor_reproduces_on_pinned_engine(name: str) -> None:
    flash = REF["results"]["0.2.2"]["reference"]["electrolyte_flash"][name]
    _check_flash_anchor(flash)


def test_flash_anchor_negative_controls() -> None:
    bic = REF["results"]["0.2.2"]["reference"]["electrolyte_flash"]["bicarbonation"]

    bad_solid = deepcopy(bic)
    bad_solid["direct_engine_solve_at_anchor"]["solid_amounts_mol"][0] *= 1.0 + 1e-7
    with pytest.raises(AssertionError):
        _check_flash_anchor(bad_solid)

    bad_dens = deepcopy(bic)
    bad_dens["dens_mol_liq_mol_m3"] *= 0.5
    with pytest.raises(AssertionError):
        _check_flash_anchor(bad_dens)

    bad_live_zero = deepcopy(bic)
    phase_comp = bad_live_zero["direct_engine_solve_at_anchor"]["phase_component_mol"]
    assert phase_comp["Vap|lithium-cation"] == 0.0
    phase_comp["Vap|lithium-cation"] = 5e-9
    with pytest.raises(AssertionError, match="exact-zero"):
        _check_flash_anchor(bad_live_zero)
