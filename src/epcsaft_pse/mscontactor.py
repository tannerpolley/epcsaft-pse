"""Close liquid-liquid or vapor-liquid streams of the IDAES MSContactor.

Steady-state stages admit two fluid streams (LL or VL) on either molar or mass
material-flow terms. Mass flows convert to the Engine's one-second molar batch using
declared physical species molar masses (kg/mol) and project back to port units at
stage outlets.

With ``energy=True`` each stage frees its temperature and closes one balance on the
Engine's completed reference basis. Reactive LL requires phase enthalpy callbacks.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from epcsaft import Mixture
from epcsaft import equilibrium as eq
from idaes.core import MaterialFlowBasis  # type: ignore[import-untyped]

from ._contactor.circuit import SXCircuitResult, SXSection, initialize_sx_circuit
from ._contactor.dynamics import attach_dynamics
from ._contactor.energy import (
    _inlet_enthalpy,
    admit_energy_phases,
    check_reactive_inlets,
)
from ._contactor.flows import admit_flow_basis, resolve_molar_masses
from ._contactor.guards import (
    SaltDomain,
    admit_salt_domain,
    check_third_phase,
    packet_domains,
)
from ._contactor.imposed_rows import (
    Pair,
    _imposed_rows,
    _install_reactions,
    _ReactionPackage,
    mscontactor_reactions,
    stage_reactions,
)
from ._contactor.solids import (
    SolidInlets,
    admit_solid,
    install_sinks,
    preserve_initialization,
    solid_inlets,
)
from ._contactor.stages import ContactorEquilibrium, assemble_stages, require_unstaged
from ._contactor.streams import (
    Species,
    admit_phases,
    admit_unit,
    fluid_phases,
    normalize_species,
)

__all__ = [
    "ContactorEquilibrium",
    "Pair",
    "SXCircuitResult",
    "SXSection",
    "_ReactionPackage",
    "_imposed_rows",
    "_inlet_enthalpy",
    "adapt_mscontactor",
    "check_reactive_inlets",
    "check_third_phase",
    "initialize_sx_circuit",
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
    reaction_keys: Mapping[str | int, str | Pair] | None = None,
    aqueous: str | None = None,
    organic: str | None = None,
    streams: Sequence[str] | None = None,
    species: Species | None = None,
    engine_phases: Mapping[str, str] | None = None,
    molar_masses: Mapping[str, Any] | None = None,
    counter_ion: str | None = None,
    salt_domain: SaltDomain | None = None,
    energy: bool = False,
    candidate_solids: bool = False,
    incoming_solids: SolidInlets | None = None,
    volume: Any = None,
    initial_holdup: Any = None,
    outlet_closure: Any = None,
    initial: str = "state",
    **options: Any,
) -> ContactorEquilibrium:
    """Attach equilibrium stages to an initialized MSContactor or PrOMMiS SolventExtraction.

    Steady aqueous/organic contacts check native packet salt bounds at the aqueous
    inlet and any supplementary salt_domain limits before stage construction.
    Initialization checks the organic liquid for a third-liquid witness. Repeat
    check_third_phase(adapter) after solving. No witness is not a stability certificate.

    With volume (m³), supply initial_holdup (mol by species), energy=True and
    outlet_closure(stage, t, e) returning two equations. The dynamic flowsheet
    must contain the complete grid before attachment. Discretize BACKWARD afterward.
    initial="state" fixes initial inventories, "steady" fixes their derivatives.
    Reactive VL stages use conserved amounts and need fixed liquid feeds, a
    two-phase pressure guess and, for electrolytes, a liquid counter_ion.

    Without volume, admits steady-state liquid-liquid or vapor-liquid stages with molar or mass material-flow
    terms. Stream names identify Engine phases unless mapped explicitly by ``engine_phases``;
    select stream aliases via ``streams`` (or ``aqueous``/``organic``) or let a two-stream
    contactor use its declared stream pair. Use a flat one-to-one species map or a component map per stream
    for phase-qualified names in steady isothermal fluid-fluid stages. Mass-flow streams map
    kg/s ↔ mol/s through declared physical species molar masses (stream ``mw_comp``, ``molar_masses``, or Engine parameters in kg/mol).

    With ``energy=True``, the stage temperature is free and ``stage.heat_duty`` (W)
    is fixed at zero. Reactive LL routes upstream ``phase_enthalpy[stream]`` in W
    directly to the next stage. External reactive liquids must be fixed.
    Map incoming_solids[(time, element, name)] to flow (mol/s) and, for energy,
    either enthalpy (W) or numeric temperature (K) and optional pressure (Pa,
    default problem.P). Live Pyomo flows and enthalpies can link recycle ports.
    VL accepts free solid candidates with ``candidate_solids=True``
    on Engines supporting v10 records.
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
    unit, stream_pair = admit_unit(unit, aqueous, organic, streams=streams)
    mapping = normalize_species(species, stream_pair, model.component_ids)
    mapping.require_fluid_only(unsupported=energy or volume is not None or bool(problem.solids) or candidate_solids)
    names = mapping.names
    admit_flow_basis(unit, fixed_volume=volume is not None)
    require_unstaged(unit)
    if volume is None:
        if initial_holdup is not None or outlet_closure is not None or initial != "state":
            raise ValueError("Dynamic initial conditions and outlet_closure require volume")
    else:
        if not energy:
            raise ValueError("Fixed volume requires energy=True")
        if reaction_keys is not None:
            raise ValueError("Fixed volume eliminates reaction extents and does not admit reaction_keys")
        if not problem.reactions and (counter_ion is not None or any(model.parameters.charge_numbers)):
            raise ValueError("Nonreactive fixed-volume stages require neutral species and no counter_ion")
    if volume is not None and problem.solids:
        raise ValueError("Solid removal requires steady stages")
    solids = problem.solids
    full_problem = problem
    problem = admit_solid(problem, model=model, energy=energy, candidate_solids=candidate_solids)
    inlets = solid_inlets(unit, model, full_problem, incoming_solids, energy)
    if candidate_solids:
        options["candidate_solids"] = True
    declared_phases = admit_energy_phases(problem) if energy else fluid_phases(problem)
    if volume is not None and problem.reactions and all(p.kind == "liquid" for p in declared_phases):
        raise ValueError("Dynamic two-liquid stages require a nonreactive problem")
    native_phase, phases, pressure_owner, canonical_streams = admit_phases(
        unit,
        model=model,
        declared_phases=declared_phases,
        streams=stream_pair,
        species=mapping,
        engine_phases=engine_phases,
        pressure=pressure,
    )
    settling_streams = None
    two_liquids = all(ph.kind == "liquid" for ph in declared_phases)
    if two_liquids:
        if aqueous is not None or organic is not None:
            settling_streams = stream_pair
        elif set(stream_pair) == {"aqueous", "organic"}:
            settling_streams = ("aqueous", "organic")
        elif set(native_phase.values()) == {"aqueous", "organic"}:
            by_phase = {ph: s for s, ph in native_phase.items()}
            settling_streams = (by_phase["aqueous"], by_phase["organic"])
    physical_masses = resolve_molar_masses(
        unit, stream_pair, model, names, molar_masses, settling=volume is None and settling_streams is not None
    )
    resolved_masses = physical_masses if unit.flow_basis == MaterialFlowBasis.mass else None
    native_salt, domains = packet_domains(model) if two_liquids else (False, [])
    if salt_domain is not None:
        domains.append(salt_domain)
    if native_salt or domains:
        if volume is not None or settling_streams is None or physical_masses is None:
            raise ValueError("Salt domain requires identified aqueous and organic steady liquid streams")
        admit_salt_domain(
            unit, model, domains, settling_streams, phases, names, physical_masses, resolved_masses,
        )
    if volume is not None:
        if problem.reactions and resolved_masses is not None:
            mscontactor_reactions(
                problem, model=model, species=names, flow_basis=unit.flow_basis, molar_masses=resolved_masses,
            )
        with preserve_initialization(unit, enabled=True):
            return attach_dynamics(
                unit, model=model, problem=problem, streams=canonical_streams,
                organic=settling_streams[1] if settling_streams else None,
                native_phase=native_phase, names=names, phases=phases, molar_masses=resolved_masses,
                temperature=temperature, pressure=pressure, identity_component=identity_component,
                volume=volume, initial_holdup=initial_holdup, outlet_closure=outlet_closure,
                initial=initial, counter_ion=counter_ion, options=options,
            )
    package, imposed, matrix = stage_reactions(
        unit,
        model,
        problem,
        streams=stream_pair,
        canonical_streams=canonical_streams,
        native_phase=native_phase,
        phases=phases,
        names=names,
        molar_masses=resolved_masses,
        reaction_keys=reaction_keys or {},
    )
    with preserve_initialization(unit, enabled=bool(solids) or settling_streams is not None):
        unit.equilibrium_stages = assemble_stages(
            unit,
            model=model,
            problem=problem,
            solids=solids,
            inlets=inlets,
            streams=stream_pair,
            canonical_streams=canonical_streams,
            pressure_owner=pressure_owner,
            native_phase=native_phase,
            mapping=mapping,
            phases=phases,
            molar_masses=resolved_masses,
            settling_streams=settling_streams,
            physical_masses=physical_masses,
            imposed=imposed,
            temperature=temperature,
            pressure=pressure,
            identity_component=identity_component,
            counter_ion=counter_ion,
            energy=energy,
            options=options,
        )
    _install_reactions(unit, package, phases)
    if solids:
        install_sinks(unit, canonical_streams[0], solids, names, resolved_masses)
    return ContactorEquilibrium(unit.equilibrium_stages, tuple(imposed), matrix)
