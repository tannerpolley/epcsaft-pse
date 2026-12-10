"""Close the two liquid streams of the IDAES MSContactor used by PrOMMiS.

With ``energy=True`` each stage temperature is free and the stage closes one energy
balance on the Engine's single enthalpy basis: the inlet liquids at their own T, P and
composition (row-1 molar enthalpy) plus ``heat_duty`` equal the stage's equilibrium
system enthalpy. A two-liquid nonreactive stage satisfies the inlet basis exactly (G3).
"""

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import product
from math import isclose
from typing import TYPE_CHECKING, Any

import numpy as np
from epcsaft import Mixture
from epcsaft import equilibrium as eq
from idaes.core import (  # type: ignore[import-untyped]
    FlowDirection,
    MaterialFlowBasis,
    ProcessBlock,
    declare_process_block_class,
)
from idaes.core.util import scaling as iscale  # type: ignore[import-untyped]
from idaes.models.unit_models.mscontactor import _get_state_blocks  # type: ignore[import-untyped]
from pyomo.common.config import ConfigValue  # type: ignore[import-untyped]
from pyomo.core.expr.visitor import identify_variables  # type: ignore[import-untyped]
from pyomo.environ import Block, Constraint, Expression, Var, value  # type: ignore[import-untyped]
from pyomo.environ import units as u
from pyomo.util.check_units import check_units_equivalent  # type: ignore[import-untyped]

from .block import EpcsaftBlock, EpcsaftBlockData
from .equilibrium import AMOUNT_RTOL

type Pair = tuple[str, str]  # Stream name, flowsheet component name
_MOLAR_FLOW = u.mol / u.s
_G1 = (
    "a live composition coordinate at exact zero has no Engine derivatives (G1, tannerpolley/epcsaft#516). "
    "Seed it strictly positive, or fix it at 0 to make it a structural zero"
)


def _inlet_enthalpy(
    stage: Any,
    name: str,
    state: Any,
    phase: str,
    model: Mixture,
    names: Mapping[str, str],
    counter_ion: str | None,
    *,
    derivatives: str = "exact",
    charge_tolerance: float | None = None,
) -> Any:
    """Σ_j n_j h_row1(T_in, P_in, x_in) of one inlet liquid, W, on the full model record.

    A species fixed at exact zero, or outside the stream, enters the full model record as the constant 0
    (a structural zero): it is not a coordinate, so live T, P and neutral species have derivatives.
    On an electrolyte model, combining a structurally zero ion with a live ion is refused at build time
    (Engine G1, tannerpolley/epcsaft#516).
    """
    for attr in ("temperature", "pressure"):
        if getattr(state, attr, None) is None:
            raise ValueError(f"{state.name} needs {attr} for the energy=True inlet enthalpy")
    charges = dict(zip(model.component_ids, model.parameters.charge_numbers, strict=True))
    flows, present = {}, set()
    zero_ions, live_ions = [], []
    for j in names:
        term = u.convert(state.get_material_flow_terms(phase, j), _MOLAR_FLOW) if j in state.component_list else None
        live = term is not None and any(True for _ in identify_variables(term, include_fixed=False))
        charged = charges[names[j]] != 0
        if term is not None and value(term) != 0:
            flows[j] = term
            present.add(j)
            if charged and live:
                live_ions.append(j)
        elif live:
            raise ValueError(f"{state.name}: present free species {j} is initialized at 0; {_G1}")
        else:
            flows[j] = 0 * _MOLAR_FLOW
            if charged:
                zero_ions.append(j)
    if zero_ions and live_ions:
        raise ValueError(
            f"{state.name}: structurally zero ion(s) {sorted(zero_ions)} with live ion(s) {sorted(live_ions)} "
            f"fail Engine derivatives; {_G1}"
        )
    extra: dict[str, Any] = {}
    if charge_tolerance is not None:
        extra["charge_tolerance"] = charge_tolerance
    block = EpcsaftBlock(
        model=model,
        state={"temperature": state.temperature, "pressure": state.pressure},
        composition=flows,
        species=names,
        basis="molar_flow",
        counter_ion=counter_ion if counter_ion in present else None,
        derivatives=derivatives,
        _allow_uneliminated_charge=True,
        outputs={("molar_enthalpy", None): None},
        **extra,
    )
    stage.add_component(name, block)
    block.initialize()
    return sum(flows.values()) * block.outputs["molar_enthalpy", None]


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
    if isinstance(problem.phases, eq.Discover) or len(problem.phases) != 2 or problem.solids:
        raise ValueError("Declare two liquid phases with explicit supports")
    supports = {p.name: p.support for p in problem.phases if p.kind == "liquid" and p.support is not None}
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


if TYPE_CHECKING:

    class _StageEquilibrium(ProcessBlock): ...


@declare_process_block_class("_StageEquilibrium")
class _StageEquilibriumData(EpcsaftBlockData):
    _stage_flows = True
    CONFIG = EpcsaftBlockData.CONFIG()
    CONFIG.declare("conserved_outlets", ConfigValue())

    def build(self) -> None:
        super().build()
        assert self._equilibrium is not None
        self.conserved = {
            pair: (outlet, self._equilibrium.row(("phase_comp_amount", pair)))
            for pair, outlet in self.config.conserved_outlets.items()
        }

    def initialize(self) -> None:
        try:
            super().initialize()
            for outlet, callback in self.conserved.values():
                if outlet.is_variable_type():
                    amount = value(u.convert(value(callback) * _MOLAR_FLOW, u.get_units(outlet)))
                    outlet.set_value(amount)
                    # This conserved outlet becomes an independent feed coordinate downstream.
                    if amount and iscale.get_scaling_factor(outlet) is None:
                        iscale.set_scaling_factor(outlet, 1 / abs(amount))
        except RuntimeError as error:
            # Only replay a refused anchor. The ASL identity guard cannot return
            # the mole fractions that caused its refusal.
            if "phase_boundary_not_differentiable" not in str(error):
                raise
            rows = self._equilibrium
            assert rows is not None
            anchor = eq.solve_equilibrium(self.config.model, rows.problem_at_inputs(rows.problem))
            if anchor.success and anchor.phase_count == 2:
                component = self.config.identity_component
                native = self.config.species.get(component, component)
                j = self.config.model.component_ids.index(native)
                first, second = (anchor.phase_mole_fractions(i)[j] for i in (0, 1))
                gap = rows.minimum_gap
                if first - second <= gap:
                    raise ValueError(
                        f"identity_component {component}: x[{rows.phases[0]}]={first:g}, "
                        f"x[{rows.phases[1]}]={second:g}; required difference > {gap:g}"
                    ) from error
            raise

    def audit(self) -> dict[str, Any]:
        result = super().audit()
        comparisons = {}
        for pair, (outlet, callback) in self.conserved.items():
            check: dict[str, Any] = {}
            try:
                check["flow"] = value(u.convert(outlet, _MOLAR_FLOW))
                check["callback"] = callback()
                same = isclose(check["flow"], check["callback"], rel_tol=AMOUNT_RTOL)
                check["status"] = "same" if same else "different"
            except (ValueError, RuntimeError) as error:
                check.update(status="failed", message=str(error))
            comparisons[pair] = check
        result["conserved_outlets"] = comparisons
        return result


@dataclass
class ContactorEquilibrium:
    stages: Any
    imposed: tuple[Pair, ...]
    stoichiometric_submatrix: np.ndarray

    def audit(self) -> dict[Any, dict[str, Any]]:
        """Return each native cold/stability audit and its conserved outlet comparisons (mol/s)."""
        return {index: stage.equilibrium.audit() for index, stage in self.stages.items()}


def _stage_specification(spec: Any, t: Any, e: Any, units: Any) -> Any:
    if isinstance(spec, Mapping) or getattr(spec, "is_indexed", lambda: False)():
        spec = spec[t, e]
    return spec * units if check_units_equivalent(spec, u.dimensionless) else spec


def _bind_stage_state(stage: Any, name: str, outlet: Any, attr: str, spec: Any) -> Any:
    state = getattr(outlet, attr, None)
    if state is None:
        return spec
    converted = u.convert(spec, u.get_units(state))
    if state.is_variable_type():
        state.set_value(converted)
    stage.add_component(name, Constraint(expr=state == converted))
    return state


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
    if other := options.keys() - {"derivatives", "warm_start", "minimum_gap", "continuation", "charge_tolerance"}:
        raise ValueError(f"Unsupported MSContactor equilibrium options: {sorted(other)}")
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
    if unit.config.dynamic or unit.flow_basis != MaterialFlowBasis.molar:
        raise ValueError("Stage equilibrium requires a steady-state molar-flow MSContactor")
    if hasattr(unit, "equilibrium_stages"):
        raise ValueError("MSContactor already has equilibrium stages")
    if isinstance(problem.phases, eq.Discover) or len(problem.phases) != 2 or problem.solids:
        raise ValueError("Declare two liquid phases with explicit supports")
    if energy and problem.reactions:
        # Row-1 inlet enthalpies plus a reactive stage record would count the reaction enthalpy twice.
        raise ValueError("energy=True supports nonreactive stages only; reactive stage energy (S4c-2) is deferred")
    declared = {p.name: p for p in problem.phases}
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
    physical_phases = {native_phase[s]: phases[s] for s in streams}
    package = mscontactor_reactions(
        problem, aqueous=native_phase[aqueous], phases=physical_phases, species=names
    )
    existing = unit.config.heterogeneous_reactions
    if existing is not None and (not isinstance(existing, _ReactionPackage) or existing != package):
        raise ValueError("Use the heterogeneous reaction package generated from this Problem")
    imposed, matrix = _imposed_rows(unit, package, streams, phases, reaction_keys or {})

    time = unit.flowsheet().time
    stages = Block(time, unit.elements, concrete=True)
    order = list(unit.elements)
    if aqueous_config.flow_direction == FlowDirection.backward:
        order.reverse()
    for t, e in product(time, order):
        stage = stages[t, e]
        states = {s: _get_state_blocks(unit, t, e, s) for s in streams}
        aq_in, aq_out, _ = states[aqueous]
        org_out = states[organic][1]
        if energy:
            stage_t = getattr(aq_out, "temperature", None)
            if stage_t is None or not stage_t.is_variable_type():
                raise ValueError("energy=True requires an aqueous outlet temperature Var as the stage temperature")
            guess = _stage_specification(temperature, t, e, u.K)
            stage_t.set_value(value(u.convert(guess, u.get_units(stage_t))))
        else:
            stage_t = _bind_stage_state(
                stage, "temperature_specification", aq_out, "temperature", _stage_specification(temperature, t, e, u.K)
            )
        if aqueous_config.has_pressure_balance:
            p_in = aq_in.pressure
            if aqueous_config.has_pressure_change:
                dp = getattr(unit, aqueous + "_deltaP")[t, e]
                p_in = p_in + u.convert(dp, u.get_units(p_in))
            aq_out.pressure.set_value(u.convert(p_in, u.get_units(aq_out.pressure)))
            stage_p = aq_out.pressure
        else:
            stage_p = _bind_stage_state(
                stage, "pressure_specification", aq_out, "pressure", _stage_specification(pressure, t, e, u.Pa)
            )
        _bind_stage_state(stage, "equal_temperature", org_out, "temperature", stage_t)
        _bind_stage_state(stage, "equal_pressure", org_out, "pressure", stage_p)

        feed = dict.fromkeys(names, 0 * _MOLAR_FLOW)
        outlets = {}
        for s, (inlet, outlet, side) in states.items():
            for j in outlet.component_list:
                phase = phases[s]
                for state in (inlet, side):
                    if state is not None:
                        feed[j] += u.convert(state.get_material_flow_terms(phase, j), _MOLAR_FLOW)
                outlets[s, j] = outlet.get_material_flow_terms(phase, j)
        energy_outputs = {}
        if energy:
            stage.system_enthalpy = Var(units=u.W, initialize=0.0, doc="Equilibrium system enthalpy of the stage feed")
            energy_outputs[("system_enthalpy", None)] = stage.system_enthalpy
        stage.equilibrium = _StageEquilibrium(
            mode="equilibrium",
            model=model,
            problem=problem,
            species=names,
            composition=feed,
            counter_ion=counter_ion,
            identity_component=identity_component,
            state={"temperature": stage_t, "pressure": stage_p},
            outputs={("phase_comp_amount", (native_phase[s], j)): outlets[s, j] for s, j in imposed} | energy_outputs,
            conserved_outlets={
                (native_phase[s], j): out for (s, j), out in outlets.items() if (s, j) not in imposed
            },
            **options,
        )
        stage.equilibrium.initialize()
        if energy:
            inlet_derivatives = options.get("derivatives", "exact")
            inlet_charge_tol = options.get("charge_tolerance")
            inflow = [
                _inlet_enthalpy(
                    stage,
                    f"{s}_{kind}_enthalpy",
                    state,
                    phases[s],
                    model,
                    names,
                    counter_ion,
                    derivatives=inlet_derivatives,
                    charge_tolerance=inlet_charge_tol,
                )
                for s, (inlet, _, side) in states.items()
                for kind, state in (("inlet", inlet), ("side", side))
                if state is not None
            ]
            stage.heat_duty = Var(units=u.W, initialize=0.0, doc="Heat added to the stage")
            stage.heat_duty.fix(0.0)
            stage.energy_balance = Constraint(expr=sum(inflow) + stage.heat_duty == stage.system_enthalpy)
            enthalpy = abs(value(stage.system_enthalpy))
            iscale.set_scaling_factor(stage.energy_balance, 1 / enthalpy if enthalpy else 1.0)

    unit.equilibrium_stages = stages
    _install_reactions(unit, package, phases)
    return ContactorEquilibrium(unit.equilibrium_stages, tuple(imposed), matrix)
