"""Stage blocks: one equilibrium block per (time, element) with its state bindings."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from math import isclose
from typing import TYPE_CHECKING, Any

import numpy as np
from epcsaft import Mixture, Parameters
from epcsaft import equilibrium as eq
from epcsaft.parameters import document_mapping
from idaes.core import FlowDirection, ProcessBlock, declare_process_block_class  # type: ignore[import-untyped]
from idaes.core.util import scaling as iscale  # type: ignore[import-untyped]
from idaes.models.unit_models.mscontactor import _get_state_blocks  # type: ignore[import-untyped]
from pyomo.common.config import ConfigValue  # type: ignore[import-untyped]
from pyomo.core.expr.visitor import replace_expressions  # type: ignore[import-untyped]
from pyomo.environ import Block, Constraint, Expression, Var, value  # type: ignore[import-untyped]
from pyomo.environ import units as u
from pyomo.util.check_units import check_units_equivalent  # type: ignore[import-untyped]

from .._capabilities import supports_zero_weight_properties
from ..block import EpcsaftBlock, EpcsaftBlockData
from ..equilibrium import AMOUNT_RTOL, EquilibriumRows, OutputKey
from .energy import (
    close_stage_energy_balances,
    energy_outputs,
    free_stage_temperature,
    precheck_energy_inlets,
)
from .flows import MOLAR_FLOW, from_molar_amount, stage_flows, to_molar_flow
from .guards import check_stage
from .imposed_rows import Pair
from .solids import audit_solid, select_solid, verify_anchor
from .streams import SpeciesMap, fluid_phases

if TYPE_CHECKING:

    class _StageEquilibrium(ProcessBlock): ...


@declare_process_block_class("_StageEquilibrium")
class _StageEquilibriumData(EpcsaftBlockData):
    _stage_flows = True
    CONFIG = EpcsaftBlockData.CONFIG()
    CONFIG.declare("conserved_outlets", ConfigValue())
    CONFIG.declare("imposed_mass_outlets", ConfigValue())
    CONFIG.declare("outlet_molar_masses", ConfigValue())

    def _configure_equilibrium(self) -> EquilibriumRows:
        if self.config.solids:
            self._check_charge()
            select_solid(self)
            stage = self.parent_block()
            if stage.component("system_enthalpy") is not None:
                if stage.solid_removal.is_indexed():
                    stage.solid_enthalpy = Var(stage.solid_removal.index_set(), units=u.W)
                    for name, h in stage.solid_enthalpy.items():
                        self.config.outputs["solid_enthalpy", name] = h
                else:
                    stage.solid_enthalpy = Var(units=u.W)
                    if stage.solid_removal.fixed:
                        stage.solid_enthalpy.fix(0)
                    else:
                        self.config.outputs["solid_enthalpy", self.config.solids[0].name] = stage.solid_enthalpy
        return super()._configure_equilibrium()

    def build(self) -> None:
        super().build()
        assert self._equilibrium is not None
        masses: Mapping[str, float] | None = self.config.outlet_molar_masses
        if masses is not None and self.config.imposed_mass_outlets:
            for pair, var in self.config.imposed_mass_outlets.items():
                key: OutputKey = ("phase_comp_amount", pair)
                expr = from_molar_amount(self._equilibrium.row(key), pair[1], u.get_units(var), masses)
                self.outputs[key] = var
                self._expressions[key] = expr
                self.output_constraints[key] = var == expr
        self.conserved = {
            pair: (outlet, self._equilibrium.row(("phase_comp_amount", pair)))
            for pair, outlet in self.config.conserved_outlets.items()
        }

    def reanchor(self) -> None:
        """Recompile at the live stage feed and replace the embedded ASL string in every row."""
        self._check_charge()
        rows = self._equilibrium
        assert rows is not None
        anchor = rows.problem_at_inputs(rows.problem)
        record = rows._compile(self.config, anchor)
        change = {id(rows.record): record}
        # Preserve unit conversions, caller scaling transforms and constraint identities.
        for key, expr in self._expressions.items():
            self._expressions[key] = replace_expressions(expr, change)
            row = self.output_constraints[key]
            row.set_value(replace_expressions(row.expr, change))
        for pair, (outlet, callback) in self.conserved.items():
            self.conserved[pair] = outlet, replace_expressions(callback, change)
        rows.problem, rows.record = anchor, record
        rows.args = (*rows.args[:-1], record)

    def initialize(self) -> None:
        masses: Mapping[str, float] | None = self.config.outlet_molar_masses
        try:
            super().initialize()
            for (_, j), (outlet, callback) in self.conserved.items():
                if outlet.is_variable_type():
                    amount = value(from_molar_amount(value(callback), j, u.get_units(outlet), masses))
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
        masses: Mapping[str, float] | None = self.config.outlet_molar_masses
        if masses is None:
            result = super().audit()
        else:
            comp = self._composition
            result = {}
            if comp.counter_ion is not None:
                delta = comp.imbalance()
                weight = value(comp.weights[comp.counter_ion])
                result["charge"] = {
                    "counter_ion": comp.counter_ion,
                    "delta": delta,
                    "eliminated_weight": weight,
                    "status": "passed" if weight >= 0 and delta <= self.config.charge_tolerance else "failed",
                }
            assert self._equilibrium is not None
            amounts: dict[OutputKey, Any] = {}
            for key, flow in self.outputs.items():
                if key[0] == "phase_comp_amount" and isinstance(key[1], tuple):
                    amounts[key] = to_molar_flow(flow, key[1][1], masses) * u.s
                else:
                    amounts[key] = flow * u.s
            result.update(self._equilibrium.audit(amounts))
        comparisons = {}
        for pair, (outlet, callback) in self.conserved.items():
            check: dict[str, Any] = {}
            try:
                check["flow"] = value(to_molar_flow(outlet, pair[1], masses))
                check["callback"] = callback()
                same = isclose(check["flow"], check["callback"], rel_tol=AMOUNT_RTOL)
                check["status"] = "same" if same else "different"
            except (ValueError, RuntimeError) as error:
                check.update(status="failed", message=str(error))
            comparisons[pair] = check
        result["conserved_outlets"] = comparisons
        stage = self.parent_block()
        if stage.component("phase_enthalpy") is not None:
            enthalpies = [value(h) for h in stage.phase_enthalpy.values()]
            if self.config.solids:
                enthalpies.extend(value(h) for h in stage.solid_enthalpy.values())
            total = sum(enthalpies)
            system = value(stage.system_enthalpy)
            result["enthalpy"] = {
                "phase_sum_error_W": total - system,
                "status": "same" if abs(total - system) <= 1e-12 * max(abs(system), sum(map(abs, enthalpies))) else "different",
            }
        if stage.component("settled_oa") is not None:
            result["settling"] = _settling_report(stage)
        if self.config.solids:
            result["solid"] = audit_solid(self)
        return result


def _add_settling(
    stage: Any, streams: tuple[str, str], outlets: Mapping[Pair, Any], masses: Mapping[str, float],
    stage_key: Mapping[str, str],
) -> None:
    """Evaluate both liquid roots at outlet compositions without adding solver rows."""
    cfg = stage.equilibrium.config
    masses = {stage_key[j]: mw for j, mw in masses.items()}
    stage.molar_density = Expression(streams)
    stage._missing_masses = sorted(cfg.species.keys() - masses.keys())
    if not stage._missing_masses:
        stage.mass_density = Expression(streams)
    charges = dict(zip(cfg.model.component_ids, cfg.model.parameters.charge_numbers, strict=True))
    ions = {j for j, native in cfg.species.items() if charges[native]}
    for s, label in zip(streams, ("a", "o"), strict=True):
        flows = {
            stage_key[j]: to_molar_flow(port, stage_key[j], cfg.outlet_molar_masses)
            for (stream, j), port in outlets.items() if stream == s
        }
        model, species, ion = cfg.model, cfg.species, cfg.counter_ion
        present = ions.intersection(flows)
        if present and ion not in present:
            ion = next(j for j in flows if j in present)
        if present and present != ions and not supports_zero_weight_properties():
            # Older ASL differentiates with respect to absent ions even at fixed zero.
            # Restrict the density record to this outlet's declared support.
            try:
                document = document_mapping(model.parameters)
            except ValueError as error:
                raise ValueError(
                    f"{s}: partial-ion settling derivatives require retained Engine parameters: {error}"
                ) from error
            species = {j: species[j] for j in flows}
            support = tuple(j for j in model.component_ids if j in species.values())
            model = Mixture(Parameters.from_mapping(document, components=support))
        prop = EpcsaftBlock(
            model=model, state=cfg.state, species=species, phase="liquid",
            composition={j: flows.get(j, 0 * u.mol / u.s) for j in species},
            counter_ion=ion, ion_floor=None, derivatives=cfg.derivatives, outputs={},
        )
        if label == "o":
            stage._organic_outlet = (s, flows)
            check_stage(stage, stage.index())
        stage.add_component("liquid_" + label, prop)
        stage.molar_density[s] = prop._property("density", None) * u.mol / u.m**3
        total = sum(flows.values())
        if not stage._missing_masses:
            mass = sum(rate * masses[j] for j, rate in flows.items()) * u.kg / u.mol
            stage.mass_density[s] = stage.molar_density[s] * mass / total
        stage.add_component("Q_" + label, Expression(expr=total / stage.molar_density[s]))
    stage.settled_oa = Expression(expr=stage.Q_o / stage.Q_a)


def _settling_report(stage: Any) -> dict[str, Any]:
    if stage._missing_masses:
        return {
            "status": "unavailable",
            "message": f"Missing molar masses for {stage._missing_masses}; supply molar_masses= in kg/mol",
        }
    try:
        aq, org = (value(rho) for rho in stage.mass_density.values())
    except (ValueError, RuntimeError, ArithmeticError) as error:
        return {"status": "failed", "message": str(error)}
    return {"status": "passed" if org < aq else "inverted", "rho_a_kg_m3": aq, "rho_o_kg_m3": org}


@dataclass
class ContactorEquilibrium:
    stages: Any
    imposed: tuple[Pair, ...]
    stoichiometric_submatrix: np.ndarray

    def audit(self) -> dict[Any, dict[str, Any]]:
        """Return each native cold/stability audit and its conserved outlet comparisons (mol/s)."""
        return {index: stage.equilibrium.audit() for index, stage in self.stages.items()}

    def require_light_organic(self) -> None:
        """Reject inverted or equal settled densities after solving."""
        if not self.stages:
            raise ValueError("No stages available for settling")
        for index, stage in self.stages.items():
            if stage.component("settled_oa") is None:
                raise ValueError(
                    f"Settling unavailable at stage {index}: specify aqueous= and organic= for two steady liquids"
                )
            report = _settling_report(stage)
            if report["status"] in ("failed", "unavailable"):
                raise ValueError(f"Settling {report['status']} at stage {index}: {report['message']}")
            if report["status"] == "inverted":
                raise ValueError(
                    f"Density inversion at stage {index}: rho_o={report['rho_o_kg_m3']} kg/m³ "
                    f">= rho_a={report['rho_a_kg_m3']} kg/m³"
                )


def require_unstaged(unit: Any) -> None:
    if hasattr(unit, "equilibrium_stages") or hasattr(unit, "equilibrium_dynamics"):
        raise ValueError("MSContactor already has equilibrium stages")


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


def assemble_stages(
    unit: Any,
    *,
    model: Mixture,
    problem: eq.Problem,
    solids: Sequence[eq.Solid],
    inlets: Mapping[tuple[Any, Any], dict[str, tuple[Any, Any]]],
    streams: tuple[str, str],
    canonical_streams: tuple[str, str],
    pressure_owner: str | None,
    native_phase: Mapping[str, str],
    mapping: SpeciesMap,
    phases: Mapping[str, str],
    molar_masses: Mapping[str, float] | None,
    settling_streams: tuple[str, str] | None,
    physical_masses: Mapping[str, float] | None,
    imposed: list[Pair],
    temperature: Any,
    pressure: Any,
    identity_component: str,
    counter_ion: str | None,
    energy: bool,
    options: Mapping[str, Any],
) -> Any:
    """Build and initialize the stage Block in the pressure-owning stream flow order."""
    names, stage_key = mapping.names, mapping.stage_key
    stage_masses = None if molar_masses is None else {stage_key[j]: mw for j, mw in molar_masses.items()}
    p_stream = pressure_owner if pressure_owner is not None else streams[0]
    other_p_stream = streams[1] if p_stream == streams[0] else streams[0]
    t_stream = canonical_streams[0] if energy else streams[0]
    other_t_stream = canonical_streams[1] if energy else streams[1]
    p_config = unit.config.streams[p_stream]

    time = unit.flowsheet().time
    stages = Block(time, unit.elements, concrete=True)
    order = list(unit.elements)
    if p_config.flow_direction == FlowDirection.backward:
        order.reverse()
    stage_order = list(product(time, order))
    states_by_stage: dict[tuple[Any, Any], dict[str, tuple[Any, Any, Any]]] = {
        (t, e): {s: _get_state_blocks(unit, t, e, s) for s in streams} for t, e in stage_order
    }
    if energy:
        liquids = {ph.name for ph in fluid_phases(problem) if ph.kind == "liquid"}
        precheck_energy_inlets(
            stage_order,
            states_by_stage,
            phases=phases,
            names=names,
            molar_masses=molar_masses,
            reactive_liquids=[s for s in streams if problem.reactions and native_phase[s] in liquids],
        )
    stage_pressure_exprs: dict[tuple[Any, Any], Any] = {}
    upstream_p_expr: dict[Any, Any] = {}

    for t, e in stage_order:
        stage = stages[t, e]
        states = states_by_stage[t, e]
        t_out = states[t_stream][1]
        other_t_out = states[other_t_stream][1]
        if energy:
            stage_t = free_stage_temperature(t_out, other_t_out)
            guess = _stage_specification(temperature, t, e, u.K)
            stage_t.set_value(value(u.convert(guess, u.get_units(stage_t))))
        else:
            # An unfixed outlet would request a thermal derivative even for a fixed specification.
            stage_t = _stage_specification(temperature, t, e, u.K)
            if getattr(t_out, "temperature", None) is None and getattr(other_t_out, "temperature", None) is not None:
                _bind_stage_state(stage, "temperature_specification", other_t_out, "temperature", stage_t)
            else:
                outlet_t = _bind_stage_state(stage, "temperature_specification", t_out, "temperature", stage_t)
                _bind_stage_state(stage, "equal_temperature", other_t_out, "temperature", outlet_t)
        if energy:
            _bind_stage_state(stage, "equal_temperature", other_t_out, "temperature", stage_t)

        p_in, p_out, p_side = states[p_stream]
        other_p_out = states[other_p_stream][1]
        if pressure_owner is not None:
            inlet_p = p_in.pressure
            p_chain = upstream_p_expr.get(t, p_in.pressure)
            if p_config.has_pressure_change:
                dp = getattr(unit, p_stream + "_deltaP")[t, e]
                inlet_p = inlet_p + u.convert(dp, u.get_units(inlet_p))
                p_chain = p_chain + u.convert(dp, u.get_units(p_chain))
            upstream_p_expr[t] = p_chain
            stage_pressure_exprs[t, e] = p_chain
            p_out.pressure.set_value(u.convert(inlet_p, u.get_units(p_out.pressure)))
            if (
                p_side is not None
                and getattr(p_side, "pressure", None) is not None
                and p_side.pressure.is_variable_type()
                and not p_side.pressure.fixed
            ):
                p_side.pressure.set_value(u.convert(inlet_p, u.get_units(p_side.pressure)))
            stage_p = p_out.pressure
            _bind_stage_state(stage, "equal_pressure", other_p_out, "pressure", stage_p)
        else:
            p_spec = _stage_specification(pressure, t, e, u.Pa)
            stage_pressure_exprs[t, e] = p_spec
            if getattr(p_out, "pressure", None) is None and getattr(other_p_out, "pressure", None) is not None:
                stage_p = _bind_stage_state(stage, "pressure_specification", other_p_out, "pressure", p_spec)
            else:
                stage_p = _bind_stage_state(stage, "pressure_specification", p_out, "pressure", p_spec)
                _bind_stage_state(stage, "equal_pressure", other_p_out, "pressure", stage_p)

        feed, outlets = stage_flows(states, phases, names, molar_masses, stage_key)
        if solids:
            incoming = inlets.get((t, e), {})
            rates = {s.name: incoming.get(s.name, (0 * MOLAR_FLOW, None))[0] for s in solids}
            stage.solid_inflow = Expression(list(rates), initialize=rates)
            if energy:
                stage.solid_inlet_enthalpy = Expression(expr=sum((h for _, h in incoming.values()), 0 * u.W))
            for j, native in names.items():
                for solid in solids:
                    if solid.name in incoming and (nu := solid.formula.get(native)):
                        feed[stage_key[j]] += nu * stage.solid_inflow[solid.name]
        thermal = energy_outputs(stage, problem, native_phase, solids=bool(solids)) if energy else {}
        imposed_map = {(native_phase[s], stage_key[j]): outlets[s, j] for s, j in imposed}
        direct_outputs = (
            thermal
            if molar_masses is not None
            else {("phase_comp_amount", pair): var for pair, var in imposed_map.items()} | thermal
        )
        with verify_anchor(stage):
            stage.equilibrium = _StageEquilibrium(
                mode="equilibrium",
                model=model,
                problem=problem,
                solids=solids,
                species=mapping.stage_species,
                composition=feed,
                counter_ion=stage_key.get(counter_ion, counter_ion) if counter_ion is not None else None,
                identity_component=stage_key.get(identity_component, identity_component),
                state={"temperature": stage_t, "pressure": stage_p},
                outputs=direct_outputs,
                imposed_mass_outlets=imposed_map if molar_masses is not None else None,
                conserved_outlets={
                    (native_phase[s], stage_key[j]): out for (s, j), out in outlets.items() if (s, j) not in imposed
                },
                outlet_molar_masses=stage_masses,
                **options,
            )
            stage.equilibrium.initialize()
        if settling_streams is not None:
            assert physical_masses is not None
            _add_settling(stage, settling_streams, outlets, physical_masses, stage_key)

    if energy:
        close_stage_energy_balances(
            stages,
            stage_order,
            states_by_stage,
            solids=solids,
            pressure_owner=pressure_owner,
            stage_pressure_exprs=stage_pressure_exprs,
            native_phase=native_phase,
            phases=phases,
            model=model,
            problem=problem,
            names=names,
            molar_masses=molar_masses,
            counter_ion=counter_ion,
            options=options,
        )
    return stages
