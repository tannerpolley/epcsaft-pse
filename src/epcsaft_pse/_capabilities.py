"""Independent Engine features. The zero-support extensions have no Python markers."""

import inspect
import math
from functools import cache
from typing import Any

from epcsaft import Mixture, Parameters, eos
from epcsaft import equilibrium as eq
from epcsaft.idaes import PropertyExternalFunction, asl_library, property_configuration

from .examples._salt_inputs import (
    CL,
    NA,
    NACL,
    WATER,
    K,
    halite_declaration,
    packet_root,
)


def ionic_reference_serializer() -> Any:
    return getattr(eos, "ionic_reference_asl_record", None)


def phase_margin_serializer() -> Any:
    return getattr(eos, "phase_margin_asl_record", None)


def supports_phase_enthalpy() -> bool:
    return hasattr(eq.SolvedStateObservableKind, "PhaseEnthalpy")


def supports_candidate_solids() -> bool:
    return "candidate_solids" in inspect.signature(eq.asl_record).parameters


def _held(ids: tuple[str, ...]) -> Mixture:
    return Mixture(Parameters.from_packets(packet_root(), [("held-2014-strategy2/1", ids)]))


def supports_zero_weight_properties() -> bool:
    return _zero_weight_properties(str(asl_library()))


@cache
def _zero_weight_properties(library: str) -> bool:
    model = _held((WATER, NA, K, "magnesium-cation", CL))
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
    # LiCl insertion in halite-saturated brine. Only liquid admits lithium.
    li = "lithium-cation"
    ids = (*NACL, li)
    feed = [55.508435061791985, 10.0, 10.0, 0.0]
    problem = eq.Problem(
        T=298.15,
        P=101325.0,
        phases=[eq.Phase("L", kind="liquid", support=ids)],
        feed=eq.Amounts(dict(zip(ids, feed, strict=True))),
        solids=halite_declaration(1)["solids"],
        neutral_reference=eq.NeutralReference(
            solvent=WATER, solute_molality_ratios={NA: 1.0, CL: 2.0, li: 1.0}, standard_molality_mol_per_kg=1.0
        ),
    )
    record = eq.asl_record(
        _held(ids), problem, eq.Continuation(), feed, [[0.0], [0.0], [1.0], [1.0]], [0.0], 0, 0.0
    )
    callback = PropertyExternalFunction(library=library, function="epcsaft_equilibrium_phase_component_amount")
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
        _held(NACL), phases=("liquid",), state_bounds={}, temperature_ref=298.15, pressure_ref=1e5
    )
    options = package["phases"]["liquid"]["equation_of_state_options"]
    return "bulk_relative_permittivity" in options.get("rows", {})
