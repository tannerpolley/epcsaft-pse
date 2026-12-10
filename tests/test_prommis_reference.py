"""Check the PrOMMiS a2d8904 reference record (epcsaft-pse#5 S1) against the pinned Engine."""

import json
from pathlib import Path

import epcsaft
import pytest
from epcsaft import equilibrium as eq
from epcsaft.examples.li_bicarbonate.model import case

ROOT = Path(__file__).resolve().parents[1]
PIN = json.loads((ROOT / "engine-pin.json").read_text(encoding="utf-8"))
REF = json.loads(
    (ROOT / "tests/data/prommis_a2d8904_reference.json").read_text(encoding="utf-8")
)
RTOL = REF["parity_rule"]["rtol"]
ATOL_PER_FEED = REF["parity_rule"]["atol_per_unit_feed"]
WATER_KG_MOL = REF["definitions"]["nonsx_546"]["water_molar_mass_kg_mol"]


def test_record_provenance() -> None:
    engine = REF["engines"]["0.2.2"]
    assert epcsaft.__version__ == engine["version"]
    assert (
        engine["tag"],
        engine["commit"],
        engine["wheel"],
        engine["wheel_sha256"],
    ) == (
        PIN["tag"],
        PIN["commit"],
        PIN["filename"],
        PIN["sha256"],
    )
    assert REF["prommis"]["commit"].startswith("a2d8904")
    nonsx = REF["definitions"]["nonsx_546"]
    assert nonsx["test"].endswith(
        "tests/test_material_finishing.py::test_nonsx_liquor_to_cake"
    )
    assert nonsx["lines"] == "86-140"
    assert all(row["within_parity"] for row in REF["parity_0_2_2_vs_0_2_1"].values())
    for target in REF["prommis_tests_under_0_2_2"].values():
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
    atol = ATOL_PER_FEED * flash["feed_total"]
    ids = engine.component_ids
    for p, phase in enumerate(("Liq", "Vap")):
        fractions = result.phase_mole_fractions(p)
        for i, j in enumerate(ids):
            want = expected["phase_component_mol"][f"{phase}|{j}"]
            assert result.amounts[p] * fractions[i] == pytest.approx(
                want, rel=RTOL, abs=atol
            )
    assert list(result.solid_amounts) == pytest.approx(
        expected["solid_amounts_mol"], rel=RTOL, abs=atol
    )
