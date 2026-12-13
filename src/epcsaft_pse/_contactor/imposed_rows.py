"""Reaction package, imposed transfer and reaction rows, and their material-balance generation."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from epcsaft import equilibrium as eq
from idaes.core.util import scaling as iscale  # type: ignore[import-untyped]
from pyomo.environ import Block, Expression, Var  # type: ignore[import-untyped]

from .streams import two_liquid_phases

type Pair = tuple[str, str]  # Stream name, flowsheet component name


@dataclass
class _ReactionPackage:
    reaction_idx: tuple[str | int, ...]
    reaction_stoichiometry: dict[tuple[str | int, str, str], float]
    element_list: tuple[str, ...] = ()

    def build_reaction_block(self, *sets: Any, **kwargs: Any) -> Any:
        def declare(b: Any, *index: Any) -> None:
            b.params = self

        return Block(*sets, rule=declare, **kwargs)


def mscontactor_reactions(
    problem: eq.Problem,
    *,
    aqueous: str = "aqueous",
    phases: Mapping[str, str] | None = None,
    species: Mapping[str, str] | None = None,
) -> _ReactionPackage:
    """Generate the IDAES heterogeneous package, e.g. for disjoint stream supports.

    Pass the result as heterogeneous_reactions when constructing MSContactor if
    IDAES needs a reaction package at construction. `aqueous` names the Engine
    phase. `phases` maps Engine phase names to property-package phase names.
    `species` maps flowsheet component names to Engine IDs.
    """
    declared = two_liquid_phases(problem)
    supports = {p.name: p.support for p in declared if p.kind == "liquid" and p.support is not None}
    if len(supports) != 2 or aqueous not in supports:
        raise ValueError("Declare distinct liquid phases, including the named aqueous phase, with supports")
    organic = next(s for s in supports if s != aqueous)
    phase_names = phases if phases is not None else {s: s for s in supports}
    if set(phase_names) != set(supports) or len(set(phase_names.values())) != 2:
        raise ValueError("The two stream property packages require distinct phase names")
    inverse = {native: j for j, native in species.items()} if species is not None else None
    reactions: list[str | int] = []
    nu = {}
    for i, reaction in enumerate(problem.reactions):
        r = reaction.name or i
        if r in reactions:
            raise ValueError(f"Duplicate reaction name {r!r}")
        reactions.append(r)
        for native, coeff in reaction.stoichiometry.items():
            if coeff:
                s = aqueous if native in supports[aqueous] else organic
                j = inverse[native] if inverse is not None else native
                nu[r, phase_names[s], j] = coeff
    return _ReactionPackage(tuple(reactions), nu)


def _imposed_rows(
    unit: Any,
    package: _ReactionPackage,
    streams: tuple[str, str],
    phases: dict[str, str],
    keys: Mapping[str | int, str],
) -> tuple[list[Pair], np.ndarray]:
    aqueous, organic = streams
    ids = {s: set(getattr(unit, s).component_list) for s in streams}
    transfers = list(unit.stream_component_interactions)
    if {j for _, _, j in transfers} != ids[aqueous] & ids[organic]:
        raise ValueError("MSContactor transfer terms must match all common species")
    imposed = [(organic, j) for _, _, j in transfers]
    nu = package.reaction_stoichiometry
    reactions = package.reaction_idx
    for r in reactions:
        if r in keys:
            j = keys[r]
            s = aqueous if j in ids[aqueous] else organic
        else:
            s = organic
            products = [j for (rxn, p, j), coeff in nu.items() if rxn == r and p == phases[s] and coeff > 0]
            if not products:
                raise ValueError(f"Name an aqueous reaction key for {r!r}")
            j = products[0]
        if (s, j) in imposed:
            raise ValueError(f"Repeated reaction key {(s, j)}")
        imposed.append((s, j))
    if extra := keys.keys() - set(reactions):
        raise ValueError(f"Unknown reaction keys {extra}")
    matrix = np.empty((len(imposed), len(transfers) + len(reactions)))
    for i, (s, j) in enumerate(imposed):
        matrix[i] = [(int(s == first) - int(s == second)) * (j == k) for first, second, k in transfers] + [
            nu.get((r, phases[s], j), 0) for r in reactions
        ]
    if imposed and np.linalg.matrix_rank(matrix) != len(imposed):
        raise ValueError(f"Singular imposed stoichiometric submatrix for {imposed}")
    for r, (s, j) in zip(reactions, imposed[len(transfers) :], strict=True):
        if (r, phases[s], j) not in nu:
            raise ValueError(f"Reaction key {j} does not participate in {r}")
    return imposed, matrix


def stage_reactions(
    unit: Any,
    problem: eq.Problem,
    *,
    streams: tuple[str, str],
    native_phase: Mapping[str, str],
    phases: dict[str, str],
    names: Mapping[str, str],
    reaction_keys: Mapping[str | int, str],
) -> tuple[_ReactionPackage, list[Pair], np.ndarray]:
    """Return the unit's reaction package, imposed (stream, component) rows and their submatrix."""
    aqueous, _ = streams
    physical_phases = {native_phase[s]: phases[s] for s in streams}
    package = mscontactor_reactions(
        problem, aqueous=native_phase[aqueous], phases=physical_phases, species=names
    )
    existing = unit.config.heterogeneous_reactions
    if existing is not None and (not isinstance(existing, _ReactionPackage) or existing != package):
        raise ValueError("Use the heterogeneous reaction package generated from this Problem")
    imposed, matrix = _imposed_rows(unit, package, streams, phases, reaction_keys)
    return package, imposed, matrix


def _install_reactions(unit: Any, package: _ReactionPackage, phases: dict[str, str]) -> None:
    if not package.reaction_idx:
        return
    # The compact form has no per-element reaction laws. A package installed at
    # MSContactor construction already has its own extents and generation balances.
    if hasattr(unit, "heterogeneous_reaction_extent"):
        return
    unit.config.heterogeneous_reactions = package
    time = unit.flowsheet().time
    unit.heterogeneous_reaction_extent = Var(
        time, unit.elements, package.reaction_idx, initialize=0, units=unit.uom.FLOW_MOLE
    )
    # IDAES 2.13 introduces a generation Var and equality for every phase-component.
    # Substitute their defining linear expressions directly in its existing balances.
    def generation(b: Any, t: Any, e: Any, p: str, j: str) -> Any:
        return sum(
            (
                coeff * unit.heterogeneous_reaction_extent[t, e, r]
                for r in package.reaction_idx
                if (coeff := package.reaction_stoichiometry.get((r, p, j)))
            ),
            0 * unit.uom.FLOW_MOLE,
        )

    for s, phase in phases.items():
        production = Expression(time, unit.elements, getattr(unit, s).phase_component_set, rule=generation)
        unit.add_component(s + "_heterogeneous_reactions_generation", production)
        for (t, e, j), row in getattr(unit, s + "_material_balance").items():
            lhs, rhs = row.expr.args
            scale = iscale.get_constraint_transform_applied_scaling_factor(row, default=1)
            row.set_value(lhs == rhs + scale * production[t, e, phase, j])
