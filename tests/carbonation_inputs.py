"""The PrOMMiS a2d8904 Li2CO3 carbonation model rebuilt from vendored inputs.

``tests/data/carbonation`` holds, byte for byte, two files of PrOMMiS commit
a2d8904 (``src/prommis/produced_water/data``):

- ``reference/aqueous_chloride_packets/lithium-extraction-aqueous-chlorides-option-1-primary/2/
  parameters/parameters.json`` as ``aqueous_chlorides_parameters.json``;
- ``thermodynamics/343_15_k_wang_zhou_fit.json``.

``parameters``, ``solid`` and ``carbonation_model`` transcribe
``thermodynamics/li2co3_solubility.py`` and ``process/carbonation.py::_model`` at
that commit, so the S1 reference values reproduce on the pinned Engine.
"""

import json
from functools import cache
from math import radians, sin
from pathlib import Path
from typing import Any

from epcsaft import Mixture, Parameters
from epcsaft import equilibrium as eq

DATA = Path(__file__).parent / "data" / "carbonation"
PARAMETERS = DATA / "aqueous_chlorides_parameters.json"
FIT = DATA / "343_15_k_wang_zhou_fit.json"
SHA256 = {
    PARAMETERS.name: "2ad3aecdcf338aea4f53a03a04cea4faf8934494fdb31b7e624831ec9a7cf579",
    FIT.name: "a030e64b658edb5fb0ded5f51e007763a3a81198bb8e665b512fd1e5f15aadef",
}

WATER = "water"
LI = "lithium-cation"
NA = "sodium-cation"
CL = "chloride-anion"
CARBONATE = "carbonate-anion"
LI2CO3 = "Li2CO3"
T0 = 343.15
BASIS = "molality-infinite-dilution"
LI2CO3_VOLUME = 8.35884 * 4.97375 * 6.19377 * sin(radians(114.789)) * 1e-30 * 6.02214076e23 / 4
LI2CO3_B = 2055.8035 + 0.0794774 * T0
SOURCE = {"source_id": "pabsch-figiel-2022", "locator": "Table 2 and Born equation"}
DEBYE = {"source_id": "figiel-yu-held-2025", "locator": "Eq. (4) and Pabsch 2022 Table 2 sigma"}
SOLVATION = {"source_id": "figiel-yu-held-2025", "locator": "Model Parameters paragraph, factor 1 for ions"}


def _value(number: float, unit: str, source: dict[str, str]) -> dict[str, Any]:
    return {"value": {"magnitude": number, "unit": unit}, "provenance": source}


def parameters(*, lithium_carbonate_pair: float, sodium_carbonate_pair: float, chloride: bool = True) -> Parameters:
    document = json.loads(PARAMETERS.read_text())
    document["sources"].append({"source_id": "pabsch-figiel-2022", "doi": "10.1021/acs.jced.2c00203"})
    coefficients = [
        ("segment_count", 1.0, "dimensionless", SOURCE),
        ("segment_diameter", 2.4422, "angstrom", SOURCE),
        ("dispersion_energy_over_k", 249.26, "kelvin", SOURCE),
        ("born_diameter", 2.4422, "angstrom", SOURCE),
        ("packing_diameter", 0.88 * 2.4422, "angstrom", DEBYE),
        ("debye_huckel_diameter", 0.88 * 2.4422, "angstrom", DEBYE),
        ("solvation_factor", 1.0, "dimensionless", SOLVATION),
    ]
    document["components"].append(
        {
            "component_id": CARBONATE,
            "name": "carbonate anion",
            "formula": "CO3-2",
            "fixed": {"charge_number": _value(-2, "elementary-charge", SOURCE)},
            "coefficients": [
                {"identity": f"component/{CARBONATE}/{name}", "family": name, **_value(number, unit, source)}
                for name, number, unit, source in coefficients
            ],
        }
    )
    for partner, interaction, locator in (
        (WATER, -0.25, "Table 2"),
        (NA, sodium_carbonate_pair, "Table 8 and native refit"),
        (LI, lithium_carbonate_pair, "Native refit, initialized at geometric-mean dispersion"),
    ):
        a, b = sorted((CARBONATE, partner))
        source = {"source_id": "pabsch-figiel-2022", "locator": locator}
        document["pairs"].append(
            {
                "component_id_a": a,
                "component_id_b": b,
                "coefficients": [
                    {"identity": f"pair/{a}/{b}/k_ij", "family": "k_ij", **_value(interaction, "dimensionless", source)}
                ],
            }
        )
    species = (WATER, LI, NA, CL, CARBONATE) if chloride else (WATER, LI, NA, CARBONATE)
    return Parameters.from_mapping(document, components=species)


def solid(a: float, b: float = LI2CO3_B) -> eq.Solid:
    law = eq.ReactionLogPolynomial(a, b, 0, 0, T0, 283.15, 363.15, BASIS)
    return eq.Solid(
        LI2CO3,
        formula={LI: 2, CARBONATE: 1},
        reference=eq.ReactionReference(eq.ReferenceSourceBasis.CommonMolalityInfiniteDilution, 101325.0),
        molar_volume_m3_per_mol=LI2CO3_VOLUME,
        correlation=law,
        amount=eq.Free(),
    )


@cache
def carbonation_model(chloride: bool = True) -> tuple[Mixture, eq.Solid]:
    """The a2d8904 ``_model(fit)``: fitted Mixture and Li2CO3 solid. ``chloride=False`` drops Cl⁻."""
    record = json.loads(FIT.read_text())
    values = record["parameter_values"]
    params = parameters(
        lithium_carbonate_pair=values["k_Li_CO3"],
        sodium_carbonate_pair=values["k_Na_CO3"],
        chloride=chloride,
    )
    return Mixture(params), solid(values["a"], values.get("b_K", record.get("fixed_b_K", LI2CO3_B)))


def reference_solid_mol_kg(nacl: float, *, li: float = 1.30, c: float = 1.15) -> float:
    """PrOMMiS's single-control record (``process/carbonation.py::_record``), evaluated directly.

    Feed per kg Engine water: Li, Na = NaCl + 2C - Li, Cl = NaCl and CO3 = C. Used as the
    independent S1 oracle at points the JSON record does not hold.
    """
    model, li2co3 = carbonation_model()
    mw = model.parameters.molar_masses[0]
    amounts = {WATER: 1 / mw, LI: li, NA: nacl + 2 * c - li, CL: nacl, CARBONATE: c}
    problem = eq.Problem(
        T=T0,
        P=1e5,
        phases=[eq.Phase("L", kind="liquid", support=list(amounts))],
        solids=[li2co3],
        feed=eq.Amounts(amounts),
        neutral_reference=eq.NeutralReference(
            solvent=WATER,
            solute_molality_ratios={LI: 2, NA: 1, CL: 1, CARBONATE: 1},
            standard_molality_mol_per_kg=1.0,
        ),
    )
    result = eq.solve_equilibrium(model, problem)
    assert result.success, result.message
    return float(result.solid_amounts[0])
