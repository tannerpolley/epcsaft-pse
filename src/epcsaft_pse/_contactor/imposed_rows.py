"""Reaction package, imposed transfer and reaction rows, and their material-balance generation."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from epcsaft import Mixture
from epcsaft import equilibrium as eq
from idaes.core import MaterialFlowBasis  # type: ignore[import-untyped]
from idaes.core.util import scaling as iscale  # type: ignore[import-untyped]
from pyomo.environ import Block, Expression, Var  # type: ignore[import-untyped]

from .flows import component_molar_masses
from .solids import admit_solid
from .streams import Species, fluid_phases, normalize_species

type Pair = tuple[str, str]  # Stream name, flowsheet component name
_REACTION_MASS_RTOL = 1e-12
_PIVOT_TOL = 1e-8


@dataclass
class _ReactionPackage:
    reaction_idx: tuple[str | int, ...]
    reaction_stoichiometry: dict[tuple[str | int, str, str], float]
    element_list: tuple[str, ...] = ()
    transfers: dict[str | int, tuple[str, str, str, str]] = field(default_factory=dict)

    def build_reaction_block(self, *sets: Any, **kwargs: Any) -> Any:
        def declare(b: Any, *index: Any) -> None:
            b.params = self

        return Block(*sets, rule=declare, **kwargs)


def mscontactor_reactions(
    problem: eq.Problem,
    *,
    model: Mixture | None = None,
    aqueous: str | None = None,
    phases: Mapping[str, str] | None = None,
    species: Species | None = None,
    flow_basis: Any = MaterialFlowBasis.molar,
    molar_masses: Mapping[str, Any] | None = None,
) -> _ReactionPackage:
    """Generate the IDAES heterogeneous reaction package for LL or VL stages.

    A nested ``species`` map is keyed by Engine phase, then flowsheet component.
    Shared species with distinct names receive a separate transfer extent.
    Pass the result as ``heterogeneous_reactions`` when constructing ``MSContactor``
    (or ``heterogeneous_reaction_package`` for ``SolventExtraction``) if IDAES needs a
    reaction package at construction. In ``MaterialFlowBasis.mass``, declared species molar
    masses must conserve mass across each reaction within ``1e-12`` of its mass turnover;
    supply mass-consistent ``molar_masses`` (or stream ``mw_comp``) when packet masses are
    rounded. Stoichiometric coefficients are dimensionless mass turnover ratios so
    ``FLOW_MASS`` extents generate mass-consistent species rates.
    """
    if flow_basis not in (MaterialFlowBasis.molar, MaterialFlowBasis.mass):
        raise ValueError(f"Unsupported flow_basis {flow_basis!r}; select MaterialFlowBasis.molar or mass")
    labels = [] if isinstance(problem.phases, eq.Discover) else [p.name for p in problem.phases]
    mapping = normalize_species(species, labels, model.component_ids if model is not None else None)
    mapping.require_fluid_only(unsupported=bool(problem.solids))
    problem = admit_solid(problem, model=model)
    declared = fluid_phases(problem)
    supports = {p.name: tuple(p.support) for p in declared if p.support is not None}
    if aqueous is not None and aqueous not in supports:
        raise ValueError(f"Declared phases {tuple(supports)} do not contain {aqueous!r}")
    primary_phase = (
        aqueous
        if aqueous is not None
        else min(declared, key=lambda p: (p.kind != "liquid", p.name)).name
    )
    phase_names = dict(phases) if phases is not None else {s: s for s in supports}
    if set(phase_names) != set(supports) or len(set(phase_names.values())) != 2:
        raise ValueError("Map the two declared Engine phases onto distinct property-package phase names")

    all_native = {c for sup in supports.values() for c in sup}
    names_map = mapping.names if species is not None or model is not None else {c: c for c in sorted(all_native)}
    if not all_native <= set(names_map.values()):
        raise ValueError("Map flowsheet components one-to-one onto Engine species")
    inverse = {}
    for phase, support in supports.items():
        ports = mapping.by_stream.get(phase, names_map)
        inverse[phase] = {native: j for j, native in ports.items() if native in support}
        if mapping.by_stream and set(ports.values()) != set(support):
            raise ValueError(f"{phase} components must map one-to-one onto its declared support")
    secondary_phase = next(phase for phase in supports if phase != primary_phase)
    first, second = inverse[primary_phase], inverse[secondary_phase]
    carriers = second | first
    aliases = {c for c in first.keys() & second.keys() if first[c] != second[c]}
    masses = None
    mass_reactions = flow_basis == MaterialFlowBasis.mass and bool(problem.reactions)
    if mass_reactions or aliases:
        masses = component_molar_masses(model, names_map, molar_masses, required=mass_reactions)
        if not mass_reactions:
            masses = None

    reactions: list[str | int] = []
    nu: dict[tuple[str | int, str, str], float] = {}
    for i, reaction in enumerate(problem.reactions):
        r: str | int = reaction.name or i
        if r in reactions:
            raise ValueError(f"Duplicate reaction name {r!r}")
        reactions.append(r)
        active = [(native, float(coeff)) for native, coeff in reaction.stoichiometry.items() if coeff]
        if not active:
            raise ValueError(f"Reaction {r!r} has no nonzero stoichiometric coefficients")
        for native, _ in active:
            if native not in all_native:
                raise ValueError(f"Reaction {r!r} species {native!r} is not in any declared phase support")
        scale = 1.0
        if masses is not None:
            dm = math.fsum(coeff * masses[carriers[native]] for native, coeff in active)
            turnover = 0.5 * math.fsum(abs(coeff) * masses[carriers[native]] for native, coeff in active)
            if abs(dm) > _REACTION_MASS_RTOL * turnover:
                raise ValueError(
                    f"Reaction {r!r} stoichiometry does not conserve mass under declared molar masses "
                    f"(ΔM={dm:g} kg/mol, |ΔM|/turnover={abs(dm) / turnover:.3g} > {_REACTION_MASS_RTOL:g}); "
                    "supply mass-consistent molar_masses or stream mw_comp"
                )
            scale = turnover
        for native, coeff in active:
            target = primary_phase if native in first else secondary_phase
            j = inverse[target][native]
            weight = coeff if masses is None else (coeff * masses[j] / scale)
            nu[r, phase_names[target], j] = weight
    transfers: dict[str | int, tuple[str, str, str, str]] = {}
    for native in model.component_ids if model is not None else supports[primary_phase]:
        if native not in aliases:
            continue
        r = f"transfer:{native}"
        if r in reactions:
            raise ValueError(f"Transfer name {r!r} collides with a reaction name")
        a, b = phase_names[primary_phase], phase_names[secondary_phase]
        transfers[r] = (a, first[native], b, second[native])
        nu[r, a, first[native]] = 1.0
        nu[r, b, second[native]] = -1.0
    return _ReactionPackage((*reactions, *transfers), nu, transfers=transfers)


def _canonical_streams(unit: Any, streams: tuple[str, str], phases: Mapping[str, str]) -> tuple[str, str]:
    def key(s: str) -> tuple[bool, str]:
        phase_obj = getattr(getattr(unit, s).params, phases[s], None)
        is_vapor = bool(phase_obj is not None and phase_obj.is_vapor_phase())
        return (is_vapor, s)

    ordered = sorted(streams, key=key)
    return ordered[0], ordered[1]


def _residual_projection(vec: np.ndarray, basis: list[np.ndarray]) -> tuple[float, np.ndarray]:
    proj = vec.copy()
    for _ in range(2):
        for q in basis:
            proj -= float(np.dot(proj, q)) * q
    return float(np.linalg.norm(proj)), proj


def _imposed_rows(
    unit: Any,
    package: _ReactionPackage,
    streams: tuple[str, str],
    phases: Mapping[str, str],
    keys: Mapping[str | int, str | Pair],
    *,
    canonical_streams: tuple[str, str] | None = None,
    component_order: Sequence[str] | None = None,
    species: Mapping[str, str] | None = None,
    molar_masses: Mapping[str, float] | None = None,
) -> tuple[list[Pair], np.ndarray]:
    primary, secondary = (
        canonical_streams if canonical_streams is not None else _canonical_streams(unit, streams, phases)
    )
    ids = {s: set(getattr(unit, s).component_list) for s in streams}
    common = ids[primary] & ids[secondary]
    transfers = [(a, b, j, j) for a, b, j in unit.stream_component_interactions]
    if {j for _, _, j, _ in transfers} != common:
        raise ValueError("MSContactor transfer terms must match all common species")
    nu = package.reaction_stoichiometry
    by_phase = {p: s for s, p in phases.items()}
    transfers.extend((by_phase[a], by_phase[b], j, k) for a, j, b, k in package.transfers.values())
    reactions = [r for r in package.reaction_idx if r not in package.transfers]
    names = species if species is not None else {j: j for j in ids[primary] | ids[secondary]}
    if extra := keys.keys() - set(reactions):
        raise ValueError(f"Unknown reaction keys {extra}")

    order = (
        [j for j in component_order if j in ids[primary] | ids[secondary]]
        if component_order is not None
        else sorted(ids[primary] | ids[secondary])
    )
    total_cols = len(transfers) + len(reactions)
    if total_cols == 0:
        return [], np.empty((0, 0))

    def build_row(s: str, j: str, *, molar_projection: bool = False) -> np.ndarray:
        mw_scale = (1.0 / molar_masses[j]) if (molar_projection and molar_masses is not None) else 1.0
        return np.array(
            [int((s, j) == (a, k)) - int((s, j) == (b, other)) for a, b, k, other in transfers]
            + [float(nu.get((r, phases[s], j), 0.0)) * mw_scale for r in reactions],
            dtype=float,
        )

    all_pairs: list[Pair] = (
        [(secondary, j) for j in order if j in ids[secondary]]
        + [(primary, j) for j in order if j in ids[primary]]
    )
    raw_rows = {pair: build_row(*pair) for pair in all_pairs}
    pivot_rows = {pair: build_row(*pair, molar_projection=True) for pair in all_pairs}
    full_matrix = np.vstack([pivot_rows[pair] for pair in all_pairs])
    col_norms = np.linalg.norm(full_matrix, axis=0)
    scaled_rows = {
        pair: np.divide(vec, col_norms, out=np.zeros_like(vec), where=col_norms > 0)
        for pair, vec in pivot_rows.items()
    }

    explicit_chosen: dict[str | int, Pair] = {}
    explicit_used: set[Pair] = set()
    for r in reactions:
        if r not in keys:
            continue
        spec = keys[r]
        if isinstance(spec, tuple) and len(spec) == 2 and isinstance(spec[0], str) and isinstance(spec[1], str):
            s, j = spec
            if s not in ids or j not in ids[s]:
                raise ValueError(f"Unknown reaction key {spec!r} for {r!r}")
        elif isinstance(spec, str):
            j = spec
            if j not in ids[primary] and j not in ids[secondary]:
                raise ValueError(f"Unknown reaction key {j!r} for {r!r}")
            s = primary if j in ids[primary] else secondary
        else:
            raise ValueError(f"Invalid reaction key {spec!r} for {r!r}")
        pair = (s, j)
        if pair in explicit_used:
            raise ValueError(f"Repeated reaction key {pair}")
        explicit_used.add(pair)
        explicit_chosen[r] = pair

    other_port = {j: j for j in common}
    for _, j, _, k in package.transfers.values():
        other_port[k] = j
    transfer_pairs: list[Pair] = []
    for k in order:
        if k not in other_port:
            continue
        pair = (secondary, k)
        if pair in explicit_used:
            pair = (primary, other_port[k])
            if pair in explicit_used:
                raise ValueError(
                    f"Conflicting reaction keys on shared species {names[k]!r}: interphase transfer requires one port"
                )
        transfer_pairs.append(pair)

    def coefficients(r: str | int, j: str) -> list[float]:
        return [nu.get((r, phases[s], k), 0.0) for s, k in all_pairs if names[k] == names[j]]

    used: set[Pair] = set(transfer_pairs) | explicit_used
    basis: list[np.ndarray] = []
    for pair in transfer_pairs:
        nrm, proj = _residual_projection(scaled_rows[pair], basis)
        if nrm > _PIVOT_TOL:
            basis.append(proj / nrm)

    chosen: dict[str | int, Pair] = dict(explicit_chosen)
    for r in reactions:
        if r not in explicit_chosen:
            continue
        nrm, proj = _residual_projection(scaled_rows[explicit_chosen[r]], basis)
        if nrm > _PIVOT_TOL:
            basis.append(proj / nrm)

    for r in reactions:
        if r in chosen:
            continue
        pool = [pair for pair in all_pairs if pair not in used]
        scored: list[tuple[int, float, int, Pair, np.ndarray]] = []
        for idx, pair in enumerate(pool):
            nrm, proj = _residual_projection(scaled_rows[pair], basis)
            if nrm <= _PIVOT_TOL:
                continue
            _, j = pair
            net = sum(coefficients(r, j))
            tier = 0 if net > 0 else (1 if net != 0 else 2)
            scored.append((tier, -nrm, idx, pair, proj / nrm))
        if not scored:
            raise ValueError("Singular imposed stoichiometric submatrix: dependent reactions")
        scored.sort(key=lambda item: (item[0], item[1], item[2]))
        _, _, _, best_pair, unit_proj = scored[0]
        used.add(best_pair)
        chosen[r] = best_pair
        basis.append(unit_proj)

    imposed = transfer_pairs + [chosen[r] for r in reactions]
    matrix = np.vstack([raw_rows[pair] for pair in imposed])
    if imposed and (
        np.any(col_norms == 0)
        or len(basis) != len(imposed)
        or np.linalg.matrix_rank(matrix) != len(imposed)
    ):
        raise ValueError(f"Singular imposed stoichiometric submatrix for {imposed}")
    for r in reactions:
        if r in keys:
            _, j = chosen[r]
            if not any(coefficients(r, j)):
                raise ValueError(f"Reaction key {j} does not participate in {r}")
    if package.transfers:
        # Report transfer columns in the same native order as the imposed rows,
        # independent of which transfers IDAES represents as heterogeneous extents.
        columns = {names[j]: i for i, (_, _, j, _) in enumerate(transfers)}
        matrix = matrix[:, [columns[names[j]] for _, j in transfer_pairs] + list(range(len(transfers), total_cols))]
    return imposed, matrix


def _compatible_package(
    existing: _ReactionPackage,
    expected: _ReactionPackage,
    streams: tuple[str, str],
    phases: Mapping[str, str],
    component_sets: Mapping[str, set[str]],
) -> bool:
    if existing.reaction_idx != expected.reaction_idx or existing.transfers != expected.transfers:
        return False
    valid_pairs = {(phases[s], j) for s in streams for j in component_sets[s]}
    if any(
        r not in expected.reaction_idx or (p, j) not in valid_pairs
        for (r, p, j) in existing.reaction_stoichiometry
    ):
        return False
    all_components = set().union(*component_sets.values())
    for r in expected.reaction_idx:
        for j in all_components:
            got = math.fsum(existing.reaction_stoichiometry.get((r, phases[s], j), 0.0) for s in streams)
            want = math.fsum(expected.reaction_stoichiometry.get((r, phases[s], j), 0.0) for s in streams)
            if not math.isclose(got, want, rel_tol=1e-12, abs_tol=0.0):
                return False
    return True


def stage_reactions(
    unit: Any,
    model: Mixture,
    problem: eq.Problem,
    *,
    streams: tuple[str, str],
    canonical_streams: tuple[str, str],
    native_phase: Mapping[str, str],
    phases: dict[str, str],
    names: Mapping[str, str],
    molar_masses: Mapping[str, float] | None,
    reaction_keys: Mapping[str | int, str | Pair],
) -> tuple[_ReactionPackage, list[Pair], np.ndarray]:
    """Return the unit's reaction package, imposed (stream, component) rows and their submatrix."""
    physical_phases = {native_phase[s]: phases[s] for s in streams}
    generated = mscontactor_reactions(
        problem,
        model=model,
        phases=physical_phases,
        species={native_phase[s]: {j: names[j] for j in getattr(unit, s).component_list} for s in streams},
        flow_basis=unit.flow_basis,
        molar_masses=molar_masses,
    )
    existing = unit.config.heterogeneous_reactions
    component_sets = {s: set(getattr(unit, s).component_list) for s in streams}
    if existing is not None:
        if not isinstance(existing, _ReactionPackage) or not _compatible_package(
            existing, generated, streams, phases, component_sets
        ):
            raise ValueError("Use the heterogeneous reaction package generated from this Problem and flow basis")
        package = existing
    else:
        package = generated
    component_order = [j for c in model.component_ids for j, native in names.items() if native == c]
    imposed, matrix = _imposed_rows(
        unit,
        package,
        streams,
        phases,
        reaction_keys,
        canonical_streams=canonical_streams,
        component_order=component_order,
        species=names,
        molar_masses=molar_masses,
    )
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
    mb_units = unit.uom.FLOW_MOLE if unit.flow_basis == MaterialFlowBasis.molar else unit.uom.FLOW_MASS
    unit.heterogeneous_reaction_extent = Var(
        time, unit.elements, package.reaction_idx, initialize=0, units=mb_units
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
            0 * mb_units,
        )

    for s, phase in phases.items():
        production = Expression(time, unit.elements, getattr(unit, s).phase_component_set, rule=generation)
        unit.add_component(s + "_heterogeneous_reactions_generation", production)
        for (t, e, j), row in getattr(unit, s + "_material_balance").items():
            lhs, rhs = row.expr.args
            scale = iscale.get_constraint_transform_applied_scaling_factor(row, default=1)
            row.set_value(lhs == rhs + scale * production[t, e, phase, j])
