"""Stream and phase admission of liquid-liquid and vapor-liquid contactor stages."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from epcsaft import Mixture
from epcsaft import equilibrium as eq

type Species = Mapping[str, str] | Mapping[str, Mapping[str, str]]


@dataclass
class SpeciesMap:
    names: dict[str, str]
    by_stream: dict[str, dict[str, str]]
    stage_key: dict[str, str]
    stage_species: dict[str, str]

    def require_fluid_only(self, *, unsupported: bool) -> None:
        if unsupported and len(self.names) != len(self.stage_species):
            raise ValueError(
                "Phase-qualified aliased species are supported only for steady-state isothermal "
                "fluid-fluid contactors without solids"
            )


def normalize_species(
    species: Species | None, labels: Sequence[str], components: Sequence[str] | None,
) -> SpeciesMap:
    """Keep port names distinct and give each native species one stage coordinate."""
    names: dict[str, str] = {}
    by_stream: dict[str, dict[str, str]] = {}
    if species is None:
        names = {j: j for j in components or ()}
    else:
        for key, entry in species.items():
            if isinstance(entry, str):
                names[key] = entry
            elif isinstance(entry, Mapping):
                by_stream[key] = dict(entry)
            else:
                raise TypeError("Expected a component name or a component mapping in species")
        if by_stream:
            if names:
                raise ValueError("Cannot mix flat and nested species mappings")
            if set(by_stream) != set(labels):
                raise ValueError(f"Nested species must map both {tuple(labels)}")
            for stream, ports in by_stream.items():
                if len(set(ports.values())) != len(ports):
                    raise ValueError(f"{stream} components must map one-to-one onto Engine species")
                for j, native in ports.items():
                    if names.setdefault(j, native) != native:
                        raise ValueError(f"Common component {j!r} must map to the same Engine species")
        elif len(set(names.values())) != len(names):
            raise ValueError("Map flowsheet components one-to-one onto Engine species")
    counts = Counter(names.values())
    if components is not None and set(counts) != set(components):
        raise ValueError("The stream supports must cover all Engine species")
    for native, count in counts.items():
        if count > 1 and native in names and names[native] != native:
            raise ValueError(f"Stage key collision: {native!r} maps to {names[native]!r}")
    stage_key = {j: native if counts[native] > 1 else j for j, native in names.items()}
    return SpeciesMap(names, by_stream, stage_key, {stage_key[j]: native for j, native in names.items()})


def admit_unit(
    unit: Any,
    aqueous: str | None = None,
    organic: str | None = None,
    *,
    streams: Sequence[str] | None = None,
) -> tuple[Any, tuple[str, str]]:
    """Return the MSContactor behind ``unit`` and its ordered stream pair."""
    if hasattr(unit, "mscontactor"):
        distribution = getattr(unit, "distribution_extent_constraint", None)
        if distribution is not None and distribution.active and any(row.active for row in distribution.values()):
            raise ValueError(
                "Deactivate distribution_extent_constraint: ePC-SAFT equilibrium replaces fixed distribution coefficients"
            )
        unit = unit.mscontactor
    unit_streams = tuple(unit.config.streams.keys())
    if streams is not None:
        if aqueous is not None or organic is not None:
            raise ValueError("Specify either streams or aqueous and organic, not both")
        pair = tuple(streams)
        if len(pair) != 2 or pair[0] == pair[1] or set(pair) != set(unit.streams):
            raise ValueError("Specify the two distinct MSContactor streams")
        return unit, (pair[0], pair[1])
    if aqueous is not None or organic is not None:
        first = "aqueous" if aqueous is None else aqueous
        second = "organic" if organic is None else organic
        if first == second or set(unit.streams) != {first, second}:
            raise ValueError("Specify distinct aqueous and organic MSContactor streams")
        return unit, (first, second)
    if len(unit_streams) != 2 or unit_streams[0] == unit_streams[1]:
        raise ValueError("MSContactor requires two distinct streams")
    return unit, (unit_streams[0], unit_streams[1])


def fluid_phases(problem: eq.Problem) -> Sequence[eq.Phase]:
    """Return the two declared liquid-liquid or vapor-liquid Engine phases."""
    if isinstance(problem.phases, eq.Discover) or len(problem.phases) != 2 or problem.solids:
        raise ValueError("Declare two fluid phases (liquid-liquid or vapor-liquid) without solids")
    names = {p.name for p in problem.phases}
    kinds = {p.kind for p in problem.phases}
    if len(names) != 2 or kinds not in ({"liquid"}, {"liquid", "vapor"}):
        raise ValueError("Declare distinct liquid-liquid or vapor-liquid phases")
    for p in problem.phases:
        if p.support is None or not p.support or len(set(p.support)) != len(p.support):
            raise ValueError(f"Declare an explicit unique species support for phase {p.name!r}")
    return problem.phases


def two_liquid_phases(problem: eq.Problem) -> Sequence[eq.Phase]:
    phases = fluid_phases(problem)
    if any(p.kind != "liquid" for p in phases):
        raise ValueError("Declare two liquid phases with explicit supports")
    return phases


def admit_phases(
    unit: Any,
    *,
    model: Mixture,
    declared_phases: Sequence[eq.Phase],
    streams: tuple[str, str],
    species: SpeciesMap,
    engine_phases: Mapping[str, str] | None,
    pressure: Any,
) -> tuple[dict[str, str], dict[str, str], str | None, tuple[str, str]]:
    """Map streams, components and pressure ownership onto the declared Engine phases.

    Returns (stream -> Engine phase, stream -> property-package phase,
    pressure-owning stream or None, canonical (primary, secondary) stream order).
    """
    declared = {p.name: p for p in declared_phases}
    native_phase = dict(engine_phases) if engine_phases is not None else {s: s for s in streams}
    if set(native_phase) != set(streams) or set(native_phase.values()) != set(declared) or len(declared) != 2:
        raise ValueError("Map the streams one-to-one onto the two declared Engine phase names")
    names = species.names

    charges = dict(zip(model.component_ids, model.parameters.charge_numbers, strict=True))
    for p in declared_phases:
        if p.kind == "vapor" and p.support is not None and any(charges.get(c, 0) != 0 for c in p.support):
            raise ValueError(f"Vapor phase {p.name!r} support cannot contain charged species")

    p_owners = [s for s in streams if unit.config.streams[s].has_pressure_balance]
    if len(p_owners) > 1:
        raise ValueError(f"Require no {p_owners[1]} pressure balance when {p_owners[0]} owns stage pressure")
    if len(p_owners) == 1:
        pressure_owner: str | None = p_owners[0]
        if not unit.config.streams[pressure_owner].has_feed:
            raise ValueError(f"Require a {pressure_owner} feed")
        if pressure is not None:
            raise ValueError(f"Omit pressure when the {pressure_owner} stream uses has_pressure_balance=True")
    else:
        pressure_owner = None
        if not any(unit.config.streams[s].has_feed for s in streams):
            raise ValueError(f"Require a {streams[0]} feed")
        if pressure is None:
            raise ValueError("Supply pressure when both streams use has_pressure_balance=False")

    phases: dict[str, str] = {}
    all_components: set[str] = set()
    for s in streams:
        cfg = unit.config.streams[s]
        states = getattr(unit, s)
        if cfg.has_energy_balance:
            raise ValueError(f"{s} requires has_energy_balance=False: the stage equilibrium owns the enthalpy basis")
        if (
            cfg.reaction_package is not None
            or cfg.has_rate_reactions
            or cfg.has_equilibrium_reactions
            or getattr(states, "has_inherent_reactions", False)
            or getattr(states, "include_inherent_reactions", False)
        ):
            raise ValueError(f"{s} carries stream reactions; equilibrium owns all reactions")
        js = set(states.component_list)
        all_components.update(js)
        phase = declared[native_phase[s]]
        if len(states.phase_list) != 1:
            raise ValueError(f"{s} property package must declare exactly one fluid phase")
        pkg_phase = states.phase_list.first()
        phase_obj = getattr(states.params, pkg_phase, None)
        if phase_obj is not None and (
            phase_obj.is_liquid_phase() or phase_obj.is_vapor_phase() or phase_obj.is_solid_phase()
        ):
            matches = phase_obj.is_liquid_phase() if phase.kind == "liquid" else phase_obj.is_vapor_phase()
            if not matches:
                raise ValueError(
                    f"{s} property phase {pkg_phase!r} does not match declared {phase.kind} phase {phase.name!r}"
                )
        if (
            phase.support is None
            or (species.by_stream and js != species.by_stream[s].keys())
            or len(js) != len(phase.support)
            or not js <= names.keys()
            or {names[j] for j in js} != set(phase.support)
        ):
            raise ValueError(f"{s} components must map one-to-one onto its declared {phase.kind} support")
        phases[s] = pkg_phase

    if len(set(phases.values())) != 2:
        raise ValueError("The two stream property packages require distinct phase names")
    if all_components != names.keys():
        raise ValueError("The stream supports must cover all Engine species")

    ordered = sorted(streams, key=lambda s: (declared[native_phase[s]].kind != "liquid", native_phase[s]))
    return native_phase, phases, pressure_owner, (ordered[0], ordered[1])
