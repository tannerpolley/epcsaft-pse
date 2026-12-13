"""Fixed-volume, well-mixed LL and VL stages on a dynamic IDAES flowsheet."""

from collections.abc import Mapping
from dataclasses import replace
from math import isfinite
from typing import Any

import numpy as np
import pyomo.environ as p  # type: ignore[import-untyped]
from epcsaft import GAS_CONSTANT_J_PER_MOL_K, Mixture
from epcsaft import equilibrium as eq
from idaes.core.util import scaling as isc  # type: ignore[import-untyped]
from idaes.models.unit_models.mscontactor import _get_state_blocks  # type: ignore[import-untyped]
from pyomo.common.collections import ComponentSet  # type: ignore[import-untyped]
from pyomo.core.expr.visitor import identify_variables  # type: ignore[import-untyped]
from pyomo.dae import ContinuousSet, DerivativeVar  # type: ignore[import-untyped]
from pyomo.util.subsystems import create_subsystem_block  # type: ignore[import-untyped]

from ..block import EpcsaftBlock
from ..composition import magnitude
from .energy import (
    _inlet_enthalpy,
    _neutral_vapor_model,
    free_stage_temperature,
    precheck_energy_inlets,
)
from .flows import MOLAR_FLOW, from_molar_amount, stage_flows, to_molar_flow
from .stages import ContactorEquilibrium, _bind_stage_state, _stage_specification

u = p.units


def _close_and_check_rank(b: Any, outlets: list[Any], initial: str, closure: Any) -> None:
    """Test all initial stages together, with caller inputs held constant by column selection."""
    t = b._contactor_grid[0]
    blocks = list(b.stage[t, :]) + outlets
    rows = [c for block in blocks for c in block.component_data_objects(p.Constraint, active=True)]
    owned = ComponentSet(v for block in blocks for v in block.component_data_objects(p.Var))
    # Only stage and outlet unknowns in the physical equations belong to the adapter.
    # A caller can put a free input on any block, including the stage itself.
    owned &= ComponentSet(v for row in rows for v in identify_variables(row.expr))
    owned.update(b.outlet_rate[t, ...])
    b._required_rows = ComponentSet(b.component_data_objects(p.Constraint))
    for (time, e), g in b.stage.items():
        equations = tuple(closure(g, time, e))
        if len(equations) != 2:
            raise ValueError("outlet_closure must return exactly two equations")
        g.closure = p.ConstraintList()
        for equation in equations:
            if not g.closure.add(equation).equality:
                raise ValueError("outlet_closure must return two equalities")
        b._required_rows.update(g.closure.values())
        if time == t:
            rows.extend(g.closure.values())

    states = [*b.material_holdup[t, ...], *b.energy_holdup[t, :]]
    rates = [*b.material_accumulation[t, ...], *b.energy_accumulation[t, :]]
    jac, nlp = isc.get_jacobian(create_subsystem_block(rows))
    columns = nlp.get_pyomo_variables()
    checks = [("algebraic", rates)]
    if initial == "steady":
        checks.append(("steady", states))
    for mode, unknown in checks:
        variables = owned | ComponentSet(unknown)
        matrix = jac[:, [i for i, v in enumerate(columns) if v in variables]].toarray()
        rank = np.linalg.matrix_rank(matrix)
        if matrix.shape[1] != len(rows) or rank != len(rows):
            name = getattr(closure, "__name__", str(closure))
            raise ValueError(f"outlet_closure {name}: {mode} rank {rank}/{len(rows)} at initial time")
    fixed, free = (states, rates) if initial == "state" else (rates, states)
    for v in fixed:
        v.fix()
    b._start = [(v, v.value) for v in fixed], free


def check_dynamic_contactor(model: Any) -> None:
    """Refuse a changed grid, incomplete BACKWARD equations or lost initial conditions before solve."""
    for b in model.block_data_objects(descend_into=True):
        if "_contactor_grid" not in b.__dict__:
            continue
        time = b.parent_block().flowsheet().time
        if tuple(time) != b._contactor_grid:
            raise ValueError("Dynamic contactor time grid changed after attachment")
        if time.get_discretization_info().get("scheme") != "BACKWARD Difference":
            raise ValueError("Dynamic contactor requires BACKWARD finite differences")
        for dv in (b.material_accumulation, b.energy_accumulation):
            disc = b.component(dv.local_name + "_disc_eq")
            if (
                disc is None
                or not dv.is_fully_discretized()
                or any(key not in disc or not disc[key].active for key in dv if key[0] != time.first())
            ):
                raise ValueError(f"Incomplete BACKWARD balances for {dv.name}")
        active = ComponentSet(b.component_data_objects(p.Constraint, active=True))
        if not b.active or not b._required_rows <= active:
            raise ValueError("Missing or inactive dynamic contactor closure or balance")
        for label, term in b._zero_inlets:
            if not p.is_fixed(term) or p.value(term) != 0:
                raise ValueError(f"{label} must remain fixed at zero for inlet enthalpy, rebuild the contactor")
        fixed, free = b._start
        if any(not v.fixed or v.value != x for v, x in fixed) or any(v.fixed for v in free):
            raise ValueError("Dynamic contactor initial conditions changed")


def _anchor(
    model: Mixture,
    problem: eq.Problem,
    names: Mapping[str, str],
    amounts: Any,
    volume: Any,
    temperature: Any,
    pressure: Any,
) -> tuple[dict[str, float], float, float, float]:
    if not isinstance(amounts, Mapping) or amounts.keys() != names.keys():
        raise ValueError("initial_holdup must give mol for every flowsheet species")
    m = {j: p.value(magnitude(amounts[j], u.mol)) for j in names}
    vol = p.value(magnitude(volume, u.m**3))
    if not all(isfinite(x) and x > 0 for x in (vol, *m.values())):
        raise ValueError("volume and initial_holdup must be positive and finite")
    temp = p.value(magnitude(temperature, u.K))
    tv = replace(
        problem,
        T=temp,
        P=eq.Free(p.value(magnitude(pressure, u.Pa))),
        volume_m3=vol,
        feed=eq.Amounts({names[j]: x for j, x in m.items()}),
    )
    result = eq.solve_equilibrium(model, tv)
    if not result.success or result.phase_count != 2 or result.pressure is None:
        raise ValueError(f"Initial TV equilibrium requires two phases: {result.message}")
    return m, vol, temp, result.pressure


def _close_phase_outlets(
    g: Any,
    energy_holdup: Any,
    out: dict[str, Any],
    streams: tuple[str, str],
    phases: Mapping[str, str],
    components: dict[str, list[str]],
    molar_masses: Mapping[str, float] | None,
    vol: float,
    turnover: float,
) -> None:
    """Close V and U with phase holdups, then project each well-mixed phase onto its port."""
    first, second = streams
    g.phase_amount = p.Expression(streams, rule=lambda g, s: sum(g.phase_comp_amount[s, j] for j in components[s]))
    g.phase_volume = p.Expression(streams, rule=lambda g, s: g.phase_amount[s] / g.density[s])
    g.volume_balance = p.Constraint(expr=sum(g.phase_volume.values()) == vol * u.m**3)
    energy = g.system_enthalpy - u.convert(g.pressure * vol * u.m**3, u.MJ)
    energy_holdup.set_value(p.value(energy))
    g.energy_definition = p.Constraint(expr=energy_holdup == energy)
    h1 = (u.convert(g.system_enthalpy, u.J) - g.phase_amount[second] * g.second_enthalpy) / g.phase_amount[first]
    g.enthalpy_flow = p.Expression(
        streams,
        initialize={
            first: g.outlet_rate[first] * h1,
            second: g.outlet_rate[second] * g.second_enthalpy,
        },
    )
    g.port = p.ConstraintList()
    for s in streams:
        rate = g.outlet_rate[s]
        rate.set_value(turnover * p.value(g.phase_amount[s]))
        isc.set_scaling_factor(rate, 1 / rate.value)
        for v in (out[s].temperature, out[s].pressure):
            isc.set_scaling_factor(v, 1 / v.value, overwrite=False)
        for j in components[s]:
            port = out[s].get_material_flow_terms(phases[s], j)
            expr = from_molar_amount(
                rate / MOLAR_FLOW * g.phase_comp_amount[s, j] / g.phase_amount[s], j, u.get_units(port), molar_masses
            )
            if port.is_variable_type() and not port.fixed:
                port.set_value(p.value(expr))
                isc.set_scaling_factor(port, 1 / port.value, overwrite=False)
            isc.set_scaling_factor(g.port.add(port == expr), 1 / p.value(expr))
    thermal = p.value(sum(g.phase_amount.values())) * GAS_CONSTANT_J_PER_MOL_K * p.value(u.convert(g.temperature, u.K))
    scale = 1 / (abs(p.value(energy)) or thermal / 1e6)
    isc.set_scaling_factor(g.system_enthalpy, scale)
    isc.set_scaling_factor(g.equilibrium.output_constraints["system_enthalpy", None], scale)
    isc.set_scaling_factor(g.energy_definition, scale)
    isc.set_scaling_factor(energy_holdup, scale)
    isc.set_scaling_factor(g.volume_balance, 1 / vol)
    isc.set_scaling_factor(g.equal_temperature, 1 / out[second].temperature.value)
    isc.set_scaling_factor(g.equal_pressure, 1 / out[second].pressure.value)


def attach_dynamics(
    unit: Any,
    *,
    model: Mixture,
    problem: eq.Problem,
    streams: tuple[str, str],
    native_phase: Mapping[str, str],
    names: dict[str, str],
    phases: Mapping[str, str],
    molar_masses: Mapping[str, float] | None,
    temperature: Any,
    pressure: Any,
    identity_component: str,
    volume: Any,
    initial_holdup: Any,
    outlet_closure: Any,
    initial: str,
    options: Mapping[str, Any],
) -> ContactorEquilibrium:
    """Build off-unit until both the initial TV flashes and closure rank checks pass."""
    time = unit.flowsheet().time
    tu = unit.flowsheet().time_units
    if not unit.flowsheet().config.dynamic or not isinstance(time, ContinuousSet) or time.get_discretization_info():
        raise ValueError("Attach before discretization on a dynamic flowsheet")
    if initial not in ("steady", "state") or not callable(outlet_closure):
        raise ValueError("Supply outlet_closure and initial='state' or 'steady'")
    t0 = time.first()
    elements = unit.elements
    by_element = isinstance(initial_holdup, Mapping) and initial_holdup.keys() == set(elements)
    if isinstance(volume, Mapping) and volume.keys() != set(elements):
        raise ValueError("Supply volume for each element")
    anchors = {
        e: _anchor(
            model,
            problem,
            names,
            initial_holdup[e] if by_element else initial_holdup,
            volume[e] if isinstance(volume, Mapping) else volume,
            _stage_specification(temperature, t0, e, u.K),
            _stage_specification(pressure, t0, e, u.Pa),
        )
        for e in elements
    }
    b = p.Block(concrete=True)
    b._contactor_grid = tuple(time)
    b.material_holdup = p.Var(time, elements, list(names), units=u.mol)
    b.energy_holdup = p.Var(time, elements, units=u.MJ)
    b.material_accumulation = DerivativeVar(b.material_holdup, wrt=time, units=u.mol / tu, initialize=0)
    b.energy_accumulation = DerivativeVar(b.energy_holdup, wrt=time, units=u.MJ / tu, initialize=0)
    b.outlet_rate = p.Var(time, elements, streams, units=MOLAR_FLOW)
    b.heat_duty = p.Var(time, elements, units=u.W, initialize=0)
    b.heat_duty.fix()
    b.stage = p.Block(time, elements)
    first, second = streams
    assert not isinstance(problem.phases, eq.Discover)
    declared = {ph.name: ph for ph in problem.phases}
    kinds = {s: declared[native_phase[s]].kind for s in streams}
    components = {s: list(getattr(unit, s).component_list) for s in streams}
    phase_models = {s: model for s in streams}
    if kinds[second] == "vapor":
        support = declared[native_phase[second]].support
        assert support is not None
        phase_models[second] = _neutral_vapor_model(model, tuple(support))
    phase_names = {s: {j: k for j, k in names.items() if k in phase_models[s].component_ids} for s in streams}
    derivatives = options.get("derivatives", "exact")
    states = {(t, e): {s: _get_state_blocks(unit, t, e, s) for s in streams} for t, e in b.stage}
    boundary = {
        key: {
            s: (None if inlet is not None and inlet.parent_component() is getattr(unit, s) else inlet, out, side)
            for s, (inlet, out, side) in stage.items()
        }
        for key, stage in states.items()
    }
    precheck_energy_inlets(list(boundary), boundary, phases=phases, names=names, molar_masses=molar_masses)
    outgoing = {}
    initial_outlets: list[Any] = []
    b._zero_inlets = []
    seconds = p.value(u.convert(1 * tu, u.s))
    for t in time:
        # Seed each split from total boundary throughput, independent of stream direction.
        feeds = (
            (st, j, to_molar_flow(st.get_material_flow_terms(phases[s], j), j, molar_masses))
            for e in elements
            for s, (inlet, _, side) in boundary[t, e].items()
            for st in (inlet, side)
            if st is not None
            for j in components[s]
        )
        throughput = 0.0
        for st, j, term in feeds:
            flow = p.value(term)
            throughput += flow
            if flow == 0:
                # The inlet enthalpy record omits fixed zero species.
                b._zero_inlets.append((f"{st.name} {j}", term))
        for e in elements:
            g = b.stage[t, e]
            m, vol, temp, press = anchors[e]
            out = {s: states[t, e][s][1] for s in streams}
            if t == t0:
                initial_outlets.extend(out.values())
            T = free_stage_temperature(out[first], out[second])
            P = out[first].pressure
            if any(not st.pressure.is_variable_type() or st.pressure.fixed for st in out.values()):
                raise ValueError("Fixed volume requires free outlet pressures")
            T.set_value(u.convert(temp * u.K, u.get_units(T)))
            P.set_value(u.convert(press * u.Pa, u.get_units(P)))
            _bind_stage_state(g, "equal_temperature", out[second], "temperature", T)
            _bind_stage_state(g, "equal_pressure", out[second], "pressure", P)
            g.temperature = p.Expression(expr=T)
            g.pressure = p.Expression(expr=P)
            g.outlet_rate = {s: b.outlet_rate[t, e, s] for s in streams}
            g.phase_comp_amount = p.Var([(s, j) for s in streams for j in components[s]], units=u.mol)
            g.system_enthalpy = p.Var(units=u.MJ)
            # Dense indexed initializer rules write twice and invalidate a loaded Pyomo solution.
            for j in names:
                b.material_holdup[t, e, j].set_value(m[j])
                isc.set_scaling_factor(b.material_holdup[t, e, j], 1 / m[j])
            state = {"temperature": T, "pressure": P}
            g.equilibrium = EpcsaftBlock(
                mode="equilibrium",
                model=model,
                problem=problem,
                species=names,
                state=state,
                composition={j: b.material_holdup[t, e, j] for j in names},
                basis="mol",
                identity_component=identity_component,
                outputs={("phase_comp_amount", (native_phase[s], j)): n for (s, j), n in g.phase_comp_amount.items()}
                | {("system_enthalpy", None): g.system_enthalpy},
                **options,
            )
            g.equilibrium.initialize()
            g.density = p.Var(streams, units=u.mol / u.m**3)
            g.second_enthalpy = p.Var(units=u.J / u.mol)
            for s in streams:
                outputs = {("density", None): g.density[s]}
                if s == second:
                    outputs["molar_enthalpy", None] = g.second_enthalpy
                prop = EpcsaftBlock(
                    model=phase_models[s],
                    phase=kinds[s],
                    species=phase_names[s],
                    state=state,
                    composition={
                        j: g.phase_comp_amount[s, j] if j in components[s] else 0 * u.mol for j in phase_names[s]
                    },
                    basis="mol",
                    outputs=outputs,
                    derivatives=derivatives,
                )
                g.add_component("properties_" + s, prop)
                prop.initialize()
            _close_phase_outlets(
                g,
                b.energy_holdup[t, e],
                out,
                streams,
                phases,
                components,
                molar_masses,
                vol,
                throughput / sum(m.values()),
            )
            outgoing.update({out[s]: g.enthalpy_flow[s] for s in streams})

    # Both directions now have their upstream R*h expressions, including at side-feed stages.
    for (t, e), g in b.stage.items():
        feed, ports = stage_flows(states[t, e], phases, names, molar_masses)
        incoming = []
        for s, (inlet, _, side) in states[t, e].items():
            for label, st in (("inlet", inlet), ("side", side)):
                if st is None:
                    continue
                if st in outgoing:
                    incoming.append(outgoing[st])
                else:
                    incoming.append(
                        _inlet_enthalpy(
                            g,
                            label + "_" + s,
                            st,
                            phases[s],
                            phase_models[s],
                            phase_names[s],
                            None,
                            phase_kind=str(kinds[s]),
                            molar_masses=molar_masses,
                            derivatives=derivatives,
                        )
                    )
        g.material_balance = p.ConstraintList()
        for j in names:
            total = sum(to_molar_flow(ports[s, j], j, molar_masses) for s in streams if (s, j) in ports)
            row = g.material_balance.add(u.convert(b.material_accumulation[t, e, j], MOLAR_FLOW) == feed[j] - total)
            isc.set_scaling_factor(row, 1 / p.value(total))
            isc.set_scaling_factor(b.material_accumulation[t, e, j], 1 / (p.value(total) * seconds))
        net = sum(incoming) + b.heat_duty[t, e] - sum(g.enthalpy_flow.values())
        g.energy_balance = p.Constraint(
            expr=u.convert(b.energy_accumulation[t, e], u.MJ / u.s) == u.convert(net, u.MJ / u.s)
        )
        thermal = GAS_CONSTANT_J_PER_MOL_K * anchors[e][2] * sum(p.value(r) for r in g.outlet_rate.values())
        watts = max(thermal, *(abs(p.value(h)) for h in incoming))
        isc.set_scaling_factor(b.heat_duty[t, e], 1 / watts)
        isc.set_scaling_factor(g.energy_balance, 1e6 / watts)
        isc.set_scaling_factor(b.energy_accumulation[t, e], 1e6 / (watts * seconds))

    _close_and_check_rank(b, initial_outlets, initial, outlet_closure)
    unit.equilibrium_dynamics = b
    for s in streams:
        getattr(unit, s + "_material_balance").deactivate()
    unit.material_transfer_term.fix(0)
    return ContactorEquilibrium(b.stage, (), np.empty((0, 0)))
