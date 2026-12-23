"""Fixed-volume, well-mixed LL and VL stages on a dynamic IDAES flowsheet."""

from collections.abc import Mapping
from dataclasses import replace
from itertools import combinations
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

from .._capabilities import supports_zero_weight_properties
from ..block import EpcsaftBlock, EpcsaftBlockData, _stoichiometry
from ..composition import magnitude
from .energy import (
    _inlet_enthalpy,
    _neutral_vapor_model,
    _reactive_liquid_inlet_enthalpy,
    _transform_output_row,
    free_stage_temperature,
    precheck_energy_inlets,
)
from .flows import MOLAR_FLOW, from_molar_amount, stage_flows, to_molar_flow
from .guards import check_stage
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
    counter_ion: str | None,
    charge_tolerance: float,
) -> tuple[dict[str, float], float, float, float]:
    if not isinstance(amounts, Mapping) or amounts.keys() != names.keys():
        raise ValueError("initial_holdup must give mol for every flowsheet species")
    m = {j: p.value(magnitude(amounts[j], u.mol)) for j in names}
    vol = p.value(magnitude(volume, u.m**3))
    if not isfinite(vol) or vol <= 0:
        raise ValueError("volume must be positive and finite")
    if not all(isfinite(x) and x >= 0 for x in m.values()):
        raise ValueError("initial_holdup species must be nonnegative and finite")
    temp = p.value(magnitude(temperature, u.K))
    guess = p.value(magnitude(pressure, u.Pa))
    if problem.reactions:
        # Use the same charge convention as the liquid density and fixed inlet.
        probe = p.Block(concrete=True)
        probe.state = EpcsaftBlock(
            model=model,
            state={"temperature": temp, "pressure": guess},
            species=names,
            composition=m,
            basis="mol",
            counter_ion=counter_ion,
            charge_tolerance=charge_tolerance,
            outputs={},
        )
        probe.state._check_charge()
        return m, vol, temp, guess
    if not all(m.values()):
        raise ValueError("Nonreactive initial_holdup must be positive")
    tv = replace(
        problem,
        T=temp,
        P=eq.Free(guess),
        volume_m3=vol,
        feed=eq.Amounts({names[j]: x for j, x in m.items()}),
    )
    result = eq.solve_equilibrium(model, tv)
    if not result.success or result.phase_count != 2 or result.pressure is None:
        raise ValueError(f"Initial TV equilibrium requires two phases: {result.message}")
    return m, vol, temp, result.pressure


def _inventories(
    model: Mixture,
    problem: eq.Problem,
    keys: list[str],
    counter_ion: str | None,
    holdups: list[dict[str, float]],
) -> tuple[dict[Any, dict[str, float]], list[list[float]]]:
    """Return sparse rows A and neutral columns B in Engine order, with Aν=0 and AB=I."""
    n = len(keys)
    if not problem.reactions:
        return {j: {j: 1.0} for j in keys}, np.eye(n).tolist()
    z = model.parameters.charge_numbers
    nu = np.array([[r.stoichiometry.get(j, 0) for r in problem.reactions] for j in model.component_ids], float)
    r = nu.shape[1]
    if np.linalg.matrix_rank(nu) != r:
        raise ValueError("Dependent reactions cannot define dynamic inventories")
    if np.any(z @ nu):
        raise ValueError("Dynamic reactions must conserve charge")
    eye = np.eye(n)
    candidates = [eye[i] for i, charge in enumerate(z) if not charge]
    for i, positive in enumerate(z):
        for j, negative in enumerate(z):
            if positive > 0 > negative:
                a, b = _stoichiometry(positive, negative)
                candidates.append(a * eye[i] + b * eye[j])
    # Eliminating the counter-ion row sets its weight in every balance to zero.
    keep = [i for i, j in enumerate(keys) if j != counter_ion]
    count = len(keep) - r
    if count <= 0:
        raise ValueError("Reactions leave no independent material inventory")
    for columns in combinations(candidates, count):
        basis = np.column_stack((nu, *columns))[keep]
        if np.linalg.matrix_rank(basis) != len(keep):
            continue
        projection = np.linalg.solve(basis, np.eye(len(keep)))[r:]
        rows = {
            k: {keys[i]: float(a) for i, a in zip(keep, row, strict=True) if a} for k, row in enumerate(projection)
        }
        if all(sum(a * m[j] for j, a in row.items()) > 0 for m in holdups for row in rows.values()):
            return rows, np.column_stack(columns).tolist()
    raise ValueError("No common neutral basis with strictly positive initial inventories")


def _initialize_reactive(g: Any, temperature: Any, inventories: list[Any]) -> None:
    """Solve the t=0 split, density, volume and energy definitions at fixed T and M."""
    from ..solver import get_coupled_cyipopt_solver

    known = [temperature, *inventories]
    for v in known:
        v.fix()
    try:
        rows = list(g.component_data_objects(p.Constraint, active=True))
        sub = create_subsystem_block(rows)
        sub.scaling_factor = p.Suffix(direction=p.Suffix.EXPORT)
        for item in [*rows, *sub.input_vars.values()]:
            if (scale := isc.get_scaling_factor(item)) is not None:
                sub.scaling_factor[item] = scale
        # A second write to a current variable invalidates a caller's loaded solution.
        for v in sub.input_vars.values():
            v.stale = True
        solver = get_coupled_cyipopt_solver(sub, limited_memory=g.equilibrium.derivatives == "first_order")
        result = solver.solve(sub)
        if not p.check_optimal_termination(result):
            raise RuntimeError(f"Initial reactive fixed-volume equilibrium: {result.solver.message}")
    finally:
        for v in known:
            v.unfix()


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
    start: list[Any] | None,
) -> None:
    """Close V and U with phase holdups, then project each well-mixed phase onto its port."""
    first, second = streams
    g.phase_amount = p.Expression(streams, rule=lambda g, s: sum(g.phase_comp_amount[s, j] for j in components[s]))
    g.phase_volume = p.Expression(streams, rule=lambda g, s: g.phase_amount[s] / g.density[s])
    g.volume_balance = p.Constraint(expr=sum(g.phase_volume.values()) == vol * u.m**3)
    energy = g.system_enthalpy - u.convert(g.pressure * vol * u.m**3, u.MJ)
    energy_holdup.set_value(p.value(energy))
    g.energy_definition = p.Constraint(expr=energy_holdup == energy)
    thermal = p.value(sum(g.phase_amount.values())) * GAS_CONSTANT_J_PER_MOL_K * p.value(u.convert(g.temperature, u.K))
    scale = 1 / (abs(p.value(energy)) or thermal / 1e6)
    isc.set_scaling_factor(g.system_enthalpy, scale)
    isc.set_scaling_factor(g.equilibrium.output_constraints["system_enthalpy", None], scale)
    isc.set_scaling_factor(g.energy_definition, scale)
    isc.set_scaling_factor(energy_holdup, scale)
    isc.set_scaling_factor(g.volume_balance, 1 / vol)
    isc.set_scaling_factor(g.equal_temperature, 1 / out[second].temperature.value)
    isc.set_scaling_factor(g.equal_pressure, 1 / out[second].pressure.value)
    if start is not None:
        _initialize_reactive(g, out[first].temperature, start)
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


def attach_dynamics(
    unit: Any,
    *,
    model: Mixture,
    problem: eq.Problem,
    streams: tuple[str, str],
    organic: str | None,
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
    counter_ion: str | None,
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
    charge_tolerance = options.get("charge_tolerance", EpcsaftBlockData.CONFIG["charge_tolerance"])
    anchors = {
        e: _anchor(
            model,
            problem,
            names,
            initial_holdup[e] if by_element else initial_holdup,
            volume[e] if isinstance(volume, Mapping) else volume,
            _stage_specification(temperature, t0, e, u.K),
            _stage_specification(pressure, t0, e, u.Pa),
            counter_ion,
            charge_tolerance,
        )
        for e in elements
    }
    inverse = {native: j for j, native in names.items()}
    keys = [inverse[j] for j in model.component_ids]
    balances, matrix = _inventories(model, problem, keys, counter_ion, [a[0] for a in anchors.values()])
    b = p.Block(concrete=True)
    b._contactor_grid = tuple(time)
    b.inventory_columns = {
        k: {j: matrix[i][col] for i, j in enumerate(keys) if matrix[i][col]} for col, k in enumerate(balances)
    }
    b.material_holdup = p.Var(time, elements, list(balances), units=u.mol)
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
    if problem.reactions and any(stage[first][2] is not None for stage in boundary.values()):
        raise ValueError("Reactive liquid side feeds are not supported in dynamics")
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
            if flow == 0 and not supports_zero_weight_properties():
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
            controls = []
            for k, weights in balances.items():
                inventory = b.material_holdup[t, e, k]
                inventory.set_value(sum(a * m[j] for j, a in weights.items()))
                isc.set_scaling_factor(inventory, 1 / inventory.value)
                controls.append(inventory)
            state = {"temperature": T, "pressure": P}
            g.equilibrium = EpcsaftBlock(
                mode="equilibrium",
                model=model,
                problem=problem,
                species=names,
                state=state,
                feed_controls=controls,
                feed_matrix=matrix,
                _allow_uneliminated_charge=True,
                identity_component=identity_component,
                outputs={("phase_comp_amount", (native_phase[s], j)): n for (s, j), n in g.phase_comp_amount.items()}
                | {("system_enthalpy", None): g.system_enthalpy},
                **options,
            )
            g.equilibrium.initialize()
            if organic is not None:
                g._organic_outlet = (organic, {j: g.phase_comp_amount[organic, j] for j in components[organic]})
                check_stage(g, (t, e))
            if problem.reactions:
                # Ipopt also tests unscaled residuals. Large phase amounts can exceed
                # the absolute constraint limit at a relative split error below 1e-11.
                for key, var in g.equilibrium.outputs.items():
                    if key[0] == "phase_comp_amount":
                        _transform_output_row(g.equilibrium, key, isc.get_scaling_factor(var))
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
                    counter_ion=counter_ion if s == first else None,
                    charge_tolerance=charge_tolerance,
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
                controls if problem.reactions and t == t0 else None,
            )
            if problem.reactions and t == t0:
                anchors[e] = m, vol, temp, p.value(magnitude(P, u.Pa))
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
                elif problem.reactions and s == first:
                    incoming.append(
                        _reactive_liquid_inlet_enthalpy(
                            g,
                            label + "_" + s,
                            st,
                            phases[s],
                            model,
                            problem,
                            declared[native_phase[s]],
                            names,
                            counter_ion,
                            molar_masses=molar_masses,
                            charge_tolerance=charge_tolerance,
                        )
                    )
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
        outlet = {
            j: sum(to_molar_flow(ports[s, j], j, molar_masses) for s in streams if (s, j) in ports) for j in names
        }
        for k, weights in balances.items():
            net = sum(a * (feed[j] - outlet[j]) for j, a in weights.items())
            accumulation = b.material_accumulation[t, e, k]
            row = g.material_balance.add(u.convert(accumulation, MOLAR_FLOW) == net)
            scale = 1 / sum(abs(a) * p.value(outlet[j]) for j, a in weights.items())
            isc.set_scaling_factor(row, scale)
            isc.set_scaling_factor(accumulation, scale / seconds)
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
