"""Independent Engine features. The zero-support extensions have no Python markers."""

import inspect
import math
from functools import cache
from itertools import combinations
from typing import Any

from epcsaft import Mixture, Parameters, eos
from epcsaft import equilibrium as eq
from epcsaft.idaes import PropertyExternalFunction, asl_library, property_configuration

WATER, NA, CL = NACL = ("water", "sodium-cation", "chloride-anion")
K = "potassium-cation"


def ionic_reference_serializer() -> Any:
    return getattr(eos, "ionic_reference_asl_record", None)


def phase_margin_serializer() -> Any:
    return getattr(eos, "phase_margin_asl_record", None)


def supports_phase_enthalpy() -> bool:
    return hasattr(eq.SolvedStateObservableKind, "PhaseEnthalpy")


def supports_candidate_solids() -> bool:
    return "candidate_solids" in inspect.signature(eq.asl_record).parameters


def _probe_mixture(ids: tuple[str, ...]) -> Mixture:
    """Synthetic nonassociating solvent and ions for ASL feature detection only."""
    source = {"source_id": "probe", "locator": "synthetic electrolyte"}

    def value(magnitude: float, unit: str) -> dict[str, Any]:
        return {"value": {"magnitude": magnitude, "unit": unit}, "provenance": source}

    components = []
    for name in ids:
        charge = {WATER: 0, CL: -1, "magnesium-cation": 2}.get(name, 1)
        coefficients = [
            ("segment_count", 1.0, "dimensionless"),
            ("segment_diameter", 3.0, "angstrom"),
            ("dispersion_energy_over_k", 500.0 if name == WATER else 300.0, "kelvin"),
        ]
        if charge:
            coefficients.extend(
                [
                    ("packing_diameter", 2.7, "angstrom"),
                    ("debye_huckel_diameter", 3.0, "angstrom"),
                ]
            )
        components.append(
            {
                "component_id": name,
                "aliases": [],
                "fixed": {
                    "charge_number": value(charge, "elementary-charge"),
                    "molar_mass": value(0.018 if name == WATER else 0.03, "kg / mol"),
                },
                "coefficients": [
                    {"identity": f"component/{name}/{family}", "family": family, **value(number, unit)}
                    for family, number, unit in coefficients
                ],
            }
        )
    correlation = f"component/{WATER}/relative_permittivity/constant"
    document = {
        "schema": "epcsaft.parameters",
        "schema_version": 1,
        "document_id": "capability-probe",
        "document_version": 1,
        "purpose": "external-document",
        "sources": [{"source_id": "probe", "citation": "Synthetic fixture", "use_basis": "ASL probes only"}],
        "domains": [],
        "components": components,
        "pairs": [
            {
                "component_id_a": a,
                "component_id_b": b,
                "coefficients": [
                    {"family": "k_ij", "identity": f"pair/{a}/{b}/k_ij", **value(0, "dimensionless")}
                ],
            }
            for a, b in combinations(sorted(ids), 2)
            if WATER in (a, b) or CL in (a, b)
        ],
        "model_families": [
            {
                "family_id": f"model/{kind}",
                "kind": kind,
                "choice": choice,
                "provenance": source,
                **({"ionic_dispersion": "exclude-same-sign-ion-pairs"} if kind == "electrolyte" else {}),
            }
            for kind, choice in (
                ("association", "none"),
                ("base", "pc-saft"),
                ("electrolyte", "fully-dissociated-debye-huckel"),
                ("permittivity", "solvent-only"),
            )
        ],
        "model_coefficients": [],
        "correlations": [
            {
                "correlation_id": correlation,
                "component_id": WATER,
                "family": "relative_permittivity",
                "form": "constant",
                "independent_variables": [],
                "constant": {
                    "identity": f"{correlation}/constant",
                    "value": {"magnitude": 80, "unit": "dimensionless"},
                },
                "provenance": source,
            }
        ],
        "topology": {"presets": [], "sites": [], "edges": []},
    }
    return Mixture(Parameters.from_mapping(document, components=ids))


def supports_zero_weight_properties() -> bool:
    return _zero_weight_properties(str(asl_library()))


@cache
def _zero_weight_properties(library: str) -> bool:
    model = _probe_mixture((WATER, NA, K, "magnesium-cation", CL))
    callback = PropertyExternalFunction(library=library, function="epcsaft_pressure_property")
    # Potassium ln phi in a positive-strength NaCl/MgCl2 background.
    args = [298.15, 1e5, 1.0, 0.1, 0.0, 0.1, 0.3, eos.property_asl_record(model), "4", "0"]
    try:
        f, g, h = callback.evaluate_fgh(args, fgh=2)
    except RuntimeError as exc:
        # The old charge projection can also round the absent fraction below zero.
        if str(exc).startswith(
            (
                "epcsaft_property:support_insertion:",
                "epcsaft_property:invalid_input:invalid composition[2] fraction -",
            )
        ):
            return False
        raise
    return all(map(math.isfinite, (f, *g[:7], *h[:28])))


def supports_zero_feed_trace() -> bool:
    return _zero_feed_trace(str(asl_library()))


@cache
def _zero_feed_trace(library: str) -> bool:
    # LiCl insertion in synthetic salt-saturated brine. Only liquid admits lithium.
    li = "lithium-cation"
    ids = (*NACL, li)
    feed = [55.508435061791985, 10.0, 10.0, 0.0]
    problem = eq.Problem(
        T=298.15,
        P=101325.0,
        phases=[eq.Phase("L", kind="liquid", support=ids)],
        feed=eq.Amounts(dict(zip(ids, feed, strict=True))),
        solids=[
            eq.Solid(
                "probe-salt",
                formula={NA: 1.0, CL: 1.0},
                correlation=eq.ReactionLogPolynomial(
                    a=0.0,
                    b=0.0,
                    c=0.0,
                    d=0.0,
                    reference_temperature=298.15,
                    temperature_min=280.0,
                    temperature_max=320.0,
                    standard_state_id="probe",
                ),
                reference=eq.ReactionReference(
                    eq.ReferenceSourceBasis.CommonMolalityInfiniteDilution, 101325.0
                ),
                molar_volume_m3_per_mol=3e-5,
            )
        ],
        neutral_reference=eq.NeutralReference(
            solvent=WATER,
            solute_molality_ratios={NA: 1.0, CL: 2.0, li: 1.0},
            standard_molality_mol_per_kg=1.0,
        ),
    )
    record = eq.asl_record(
        _probe_mixture(ids), problem, eq.Continuation(), feed, [[0.0], [0.0], [1.0], [1.0]], [0.0], 0, 0.0
    )
    callback = PropertyExternalFunction(
        library=library, function="epcsaft_equilibrium_phase_component_amount"
    )
    try:
        f, g, h = callback.evaluate_fgh([problem.T, problem.P, 0.0, record, "0", "3"], fgh=2)
    except RuntimeError as exc:
        if str(exc).startswith("epcsaft_equilibrium:ionic_insertion:"):
            return False
        raise
    return bool(f == 0 and g[:3] == [0, 0, 1] and h[:6] == [0] * 6)


def supports_bulk_relative_permittivity() -> bool:
    return _bulk_relative_permittivity(str(asl_library()))


@cache
def _bulk_relative_permittivity(library: str) -> bool:
    package = property_configuration(
        _probe_mixture(NACL), phases=("liquid",), state_bounds={}, temperature_ref=298.15, pressure_ref=1e5
    )
    options = package["phases"]["liquid"]["equation_of_state_options"]
    return "bulk_relative_permittivity" in options.get("rows", {})
