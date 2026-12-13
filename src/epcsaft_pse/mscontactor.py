"""Close the two liquid streams of the IDAES MSContactor used by PrOMMiS.

With ``energy=True`` each stage temperature is free and the stage closes one energy
balance on the Engine's single enthalpy basis: the inlet liquids at their own T, P and
composition (row-1 molar enthalpy) plus ``heat_duty`` equal the stage's equilibrium
system enthalpy. A two-liquid nonreactive stage satisfies the inlet basis exactly (G3).
"""

from collections.abc import Mapping
from typing import Any

from epcsaft import Mixture
from epcsaft import equilibrium as eq

from ._contactor.energy import _inlet_enthalpy, require_nonreactive
from ._contactor.flows import require_steady_molar
from ._contactor.imposed_rows import (
    Pair,
    _imposed_rows,
    _install_reactions,
    _ReactionPackage,
    mscontactor_reactions,
    stage_reactions,
)
from ._contactor.stages import ContactorEquilibrium, assemble_stages, require_unstaged
from ._contactor.streams import admit_phases, admit_unit, two_liquid_phases

__all__ = [
    "ContactorEquilibrium",
    "Pair",
    "_ReactionPackage",
    "_imposed_rows",
    "_inlet_enthalpy",
    "adapt_mscontactor",
    "mscontactor_reactions",
]


def adapt_mscontactor(
    unit: Any,
    *,
    model: Mixture,
    problem: eq.Problem,
    temperature: Any,
    identity_component: str,
    pressure: Any = None,
    reaction_keys: Mapping[str | int, str] | None = None,
    aqueous: str = "aqueous",
    organic: str = "organic",
    species: Mapping[str, str] | None = None,
    engine_phases: Mapping[str, str] | None = None,
    counter_ion: str | None = None,
    energy: bool = False,
    **options: Any,
) -> ContactorEquilibrium:
    """Attach equilibrium stages to an initialized MSContactor or PrOMMiS SolventExtraction.

    Stream names identify Engine phases unless mapped explicitly by engine_phases. Each package supplies one
    distinct phase and molar material-flow terms. Component aliases (flowsheet to Engine) apply to both
    streams. Use flowsheet names for keys. Supply temperature in K and, when both streams disable pressure
    balances, pressure in Pa. Both specifications accept units and can be scalar or indexed by (time, element).
    Initialize feed, interior and side states before calling. Each native record
    uses one second of the incoming flows, including side streams.

    With energy=True the stage temperature (the aqueous outlet temperature Var) is free, starting from
    temperature, and stage.heat_duty (W) is fixed at 0 (adiabatic). Stage energy balance:
    Σ_inlets Σ_j n_j h_row1(T_in, P_in, x_in) + heat_duty = system_enthalpy(T, P, stage feed). Absent or
    zero-fixed species enter the full model's inlet record as the constant 0 (a structural zero). A free
    species initialized at exact zero, or a partially populated electrolyte stream combining a structurally
    zero ion with a live ion, is refused at build time (Engine G1, tannerpolley/epcsaft#516).
    """
    if other := options.keys() - {
        "derivatives",
        "warm_start",
        "minimum_gap",
        "continuation",
        "charge_tolerance",
    }:
        raise ValueError(
            f"Unsupported MSContactor equilibrium options: {sorted(other)}"
        )
    unit, streams = admit_unit(unit, aqueous, organic)
    require_steady_molar(unit)
    require_unstaged(unit)
    declared_phases = two_liquid_phases(problem)
    if energy:
        require_nonreactive(problem)
    native_phase, names, phases = admit_phases(
        unit,
        model=model,
        declared_phases=declared_phases,
        streams=streams,
        species=species,
        engine_phases=engine_phases,
        pressure=pressure,
    )
    package, imposed, matrix = stage_reactions(
        unit,
        problem,
        streams=streams,
        native_phase=native_phase,
        phases=phases,
        names=names,
        reaction_keys=reaction_keys or {},
    )
    unit.equilibrium_stages = assemble_stages(
        unit,
        model=model,
        problem=problem,
        streams=streams,
        native_phase=native_phase,
        names=names,
        phases=phases,
        imposed=imposed,
        temperature=temperature,
        pressure=pressure,
        identity_component=identity_component,
        counter_ion=counter_ion,
        energy=energy,
        options=options,
    )
    _install_reactions(unit, package, phases)
    return ContactorEquilibrium(unit.equilibrium_stages, tuple(imposed), matrix)
