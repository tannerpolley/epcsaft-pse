"""Unsalted reactive extraction calorics on a hydrated-proton convention.

The numerical window 293.15–323.15 K is for declared-branch verification.
The inherited fixed permittivity and water-based ion reference do not establish
experimental mixed-solvent caloric accuracy. The sodium acetate example retains
its original isothermal proton convention.
"""

import json
from math import log
from pathlib import Path
from typing import Any

import epcsaft as engine
from epcsaft import equilibrium as eq

from ._salt_inputs import WATER, packet_root

BUTANOL, ACID, HYDRONIUM, OH, ACETATE = (
    "1-butanol", "acetic-acid", "hydronium-cation", "hydroxide-anion", "acetate-anion",
)
SPECIES = (WATER, BUTANOL, ACID, HYDRONIUM, OH, ACETATE)
TR, P = 298.15, 100000.0
FEED = dict(zip(SPECIES, (0.8006, 1 - 0.8006 - 0.0289, 0.0289, 0, 0, 0), strict=True))


def _parameters(ids: tuple[str, ...]) -> engine.Parameters:
    """Held 2014 hydronium EOS row with the hydrated mass and Mohammad 2016 Table 3 T laws."""
    path = packet_root() / "sodium-acetate-butanol-reacting-lle/1/parameters/parameters.json"
    data = json.loads(path.read_text().replace("hydrogen-cation", HYDRONIUM))
    data["document_id"] = "hydronium-butanol-reactive-ll"
    components = {c["component_id"]: c for c in data["components"]}
    components[HYDRONIUM]["fixed"]["molar_mass"]["value"]["magnitude"] = 19.02322
    data["components"] = [components[j] for j in ids]
    data["pairs"] = [pair for pair in data["pairs"] if all(pair[f"component_id_{i}"] in ids for i in "ab")]
    pair = next(pair for pair in data["pairs"] if {pair["component_id_a"], pair["component_id_b"]} == {WATER, BUTANOL})
    k = next(c for c in pair["coefficients"] if c["family"] == "k_ij")
    del k["value"]
    k["temperature_law"] = {
        "form": "polynomial-plus-reciprocal-temperature",
        "reference_temperature": {"magnitude": 293.15, "unit": "kelvin"},
        "terms": [
            {"power": i, "coefficient": {"identity": f"k{i}", "value": {"magnitude": a, "unit": unit}}}
            for i, (a, unit) in enumerate(((-0.01436, "dimensionless"), (0.000294, "1 / kelvin")))
        ],
    }
    edges = data["topology"]["edges"]

    def endpoints(edge: Any) -> list[str]:
        return [edge[f"endpoint_{i}"]["component_id"] for i in "ab"]

    for edge in edges:
        partners = endpoints(edge)
        if set(partners) == {WATER, BUTANOL}:
            inputs = {}
            for key in ("energy_over_k", "volume"):
                inputs[key] = [next(t[key]["identity"] for t in edges if endpoints(t) == [j, j]) for j in partners]
                del edge[key]
            edge["source"] = {"kind": "combining-rule", "rule_id": "wolbach-sandler", "inputs": inputs}
            edge["energy_correction"] = {
                "identity": "water-butanol-correction", "value": {"magnitude": 0.026, "unit": "dimensionless"},
            }
    return engine.Parameters.from_mapping(data, components=ids)


def _interval(low: float, cp: float, high: float, h: float, s: float) -> list[engine.IdealInterval]:
    """NIST WebBook ideal gas Cp at 273.15, 298.15 and 400 K, with 298.15 K H and S anchors (SI)."""
    a = (cp - low) / 25
    c = ((high - cp) / (400 - TR) - a) / (400 - 273.15)
    form = engine.IdealPolynomial([cp, a + 25 * c, c], TR, h, s)
    return [engine.IdealInterval(273.15, 400, True, True, engine.IdealCorrelation(form, P))]


def neutral_calorics() -> list[list[engine.IdealInterval]]:
    # H2O subset of Engine nasa-glenn-2002-ideal-gas/1. ThermochemistryPacket converts the source R.
    water = engine.ThermochemistryPacket(Path(__file__).with_name("nasa9-water.json")).select([WATER])
    return [
        water.component_intervals[0],
        _interval(100.68, 108.03, 138.16, -277000, 361.98),  # C71363
        _interval(59.38, 63.44, 79.66, -433000, 282.84),  # C64197
    ]


def reactive_ll() -> tuple[engine.Mixture, eq.Problem]:
    """One mol of feed at 1 bar. Both liquids share the water infinite-dilution standard state."""
    model = engine.Mixture(
        _parameters(SPECIES), thermochemistry=engine.ThermochemistryRecord(P, [*neutral_calorics(), [], [], []])
    )
    reference = eq.ReactionReference(eq.ReferenceSourceBasis.CommonMolalityInfiniteDilution, P)

    def reaction(name: str, stoich: dict[str, int], a: float, b: float, c: float) -> eq.Reaction:
        law = eq.ReactionLogPolynomial(a, b, c, 0, TR, 293.15, 323.15, name)
        return eq.Reaction(stoich, name=name, reference=reference, correlation=law)

    # Goldberg, Kishore & Lennen (2002), Table 7.2 AAA. ΔH° = −410 J/mol, ΔCp° = −142 J/(mol K).
    gas_constant = engine.GAS_CONSTANT_J_PER_MOL_K
    b = -(-410 + 142 * TR) / gas_constant
    acid = reaction("HAc", {ACID: -1, WATER: -1, HYDRONIUM: 1, ACETATE: 1}, -4.756 * log(10) - b / TR, b, -142 / gas_constant)
    # Austgen (1991), R1. Convert mole fraction to molality once for the two dissolved ions.
    water = reaction("H2O", {WATER: -2, HYDRONIUM: 1, OH: 1},
                     132.899 - 22.4773 * log(TR) - 2 * log(0.01801528), -13445.9, -22.4773)

    def phase(name: str, w: float, a: float, ion: float) -> eq.Phase:
        x = [w, 1 - w - a - 2 * ion - 2e-12, a, ion + 1e-12, 1e-12, ion]
        return eq.Phase(name, kind="liquid", support=SPECIES, composition_guess=x)

    # Initial split from de Oliveira (2019) Table A.3 at 293.2 K and approximately 95 kPa.
    return model, eq.Problem(
        T=TR, P=P, feed=eq.Amounts(FEED), row_tolerance=1e-10, reactions=[acid, water],
        neutral_reference=eq.NeutralReference(
            solvent=WATER, standard_molality_mol_per_kg=1,
            solute_molality_ratios=dict(zip(SPECIES[1:], (1, 1, 2, 1, 1), strict=True)),
        ),
        phases=[phase("aq", 0.9625, 0.0158, 1e-4), phase("org", 0.5705, 0.0542, 1e-6)],
    )
