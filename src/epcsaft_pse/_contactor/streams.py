"""Stream and phase admission of the two-liquid stage."""

from collections.abc import Mapping, Sequence
from typing import Any

from epcsaft import Mixture
from epcsaft import equilibrium as eq


def admit_unit(unit: Any, aqueous: str, organic: str) -> tuple[Any, tuple[str, str]]:
    """Return the MSContactor behind `unit` and its (aqueous, organic) stream names."""
    if hasattr(unit, "mscontactor"):
        distribution = getattr(unit, "distribution_extent_constraint", None)
        if distribution is not None and distribution.active and any(row.active for row in distribution.values()):
            raise ValueError(
                "Deactivate distribution_extent_constraint: ePC-SAFT equilibrium replaces fixed distribution coefficients"
            )
        unit = unit.mscontactor
    streams = (aqueous, organic)
    if aqueous == organic or set(unit.streams) != set(streams):
        raise ValueError("Specify distinct aqueous and organic MSContactor streams")
    return unit, streams


def two_liquid_phases(problem: eq.Problem) -> Sequence[eq.Phase]:
    if isinstance(problem.phases, eq.Discover) or len(problem.phases) != 2 or problem.solids:
        raise ValueError("Declare two liquid phases with explicit supports")
    return problem.phases


def admit_phases(
    unit: Any,
    *,
    model: Mixture,
    declared_phases: Sequence[eq.Phase],
    streams: tuple[str, str],
    species: Mapping[str, str] | None,
    engine_phases: Mapping[str, str] | None,
    pressure: Any,
) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Map streams, components and pressure ownership onto the declared Engine phases.

    Returns (stream -> Engine phase, flowsheet component -> Engine ID, stream -> property-package phase).
    """
    aqueous, organic = streams
    declared = {p.name: p for p in declared_phases}
    native_phase = dict(engine_phases) if engine_phases is not None else {s: s for s in streams}
    if set(native_phase) != set(streams) or set(native_phase.values()) != set(declared) or len(declared) != 2:
        raise ValueError("Map the streams one-to-one onto the two declared Engine phase names")
    names = dict(species) if species is not None else {j: j for j in model.component_ids}
    if len(names) != len(model.component_ids) or set(names.values()) != set(model.component_ids):
        raise ValueError("Map flowsheet components one-to-one onto Engine species")
    aqueous_config = unit.config.streams[aqueous]
    if not aqueous_config.has_feed:
        raise ValueError("Require an aqueous feed")
    if unit.config.streams[organic].has_pressure_balance:
        raise ValueError("Require no organic pressure balance")
    if aqueous_config.has_pressure_balance and pressure is not None:
        raise ValueError("Omit pressure when the aqueous stream uses has_pressure_balance=True")
    if not aqueous_config.has_pressure_balance and pressure is None:
        raise ValueError("Supply pressure when both streams use has_pressure_balance=False")
    phases = {}
    all_components: set[str] = set()
    for s in streams:
        cfg = unit.config.streams[s]
        states = getattr(unit, s)
        if cfg.has_energy_balance:
            raise ValueError(f"{s} requires has_energy_balance=False: the stage equilibrium owns the enthalpy basis")
        if cfg.reaction_package is not None or states.has_inherent_reactions:
            raise ValueError(f"{s} carries stream reactions; equilibrium owns all reactions")
        js = set(states.component_list)
        all_components.update(js)
        phase = declared[native_phase[s]]
        if (
            phase.kind != "liquid"
            or phase.support is None
            or len(states.phase_list) != 1
            or len(js) != len(phase.support)
            or not js <= names.keys()
            or {names[j] for j in js} != set(phase.support)
        ):
            raise ValueError(f"{s} components must map one-to-one onto its declared liquid support")
        phases[s] = states.phase_list.first()
    if len(set(phases.values())) != 2:
        raise ValueError("The two stream property packages require distinct phase names")
    if all_components != names.keys():
        raise ValueError("The stream supports must cover all Engine species")
    return native_phase, names, phases
