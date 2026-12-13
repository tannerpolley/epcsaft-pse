"""P11b fixed-volume checks for the P8 declared MEA L + V pair (epcsaft#476, 7669924906)."""

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pyomo.environ as p  # type: ignore[import-untyped]
import pytest
from epcsaft import equilibrium as eq
from idaes.core import FlowDirection, FlowsheetBlock, MaterialFlowBasis  # type: ignore[import-untyped]
from idaes.core.util.model_statistics import degrees_of_freedom, unused_variables_set  # type: ignore[import-untyped]
from idaes.models.unit_models import MSContactor  # type: ignore[import-untyped]
from pyomo.opt import SolverResults  # type: ignore[import-untyped]
from test_conserved_energy import (
    AMINE,
    AMINEH,
    CARBAMATE,
    CO2,
    INVENTORIES,
    MEA,
    OH,
    R_Q0,
    mea_reference,
)
from test_mscontactor_dynamics import (
    K,
    _check_refinement,
    _check_steady,
    _discretize,
    _point,
    _rank_and_units,
    _refuse,
)
from test_mscontactor_flows import FluidStreamParameters, consistent_mea_masses
from test_mscontactor_reactive_vl import (
    CONTINUATION,
    LIQ_CONTROLS,
    T_LIQ_IN,
    T_VAP_IN,
    VAP_CONTROLS,
    _direct_system_enthalpy,
    _species_moles,
    _spectator_case,
)
from test_mscontactor_solids import _snapshot

from epcsaft_pse import adapt_mscontactor, get_coupled_cyipopt_solver

u = p.units
T0, P0 = R_Q0[:2]
TAU, DOWNSTREAM, STEP = 50, 30000, 20000


def _solve(model: Any, problem: Any) -> Any:
    state = eq.solve_equilibrium(model, problem)
    assert state.success and state.phase_count == len(problem.phases), state.message
    return state


def _stream(pr: Any, stream: str, T: float, P: float, flows: dict[str, float]) -> eq.Problem:
    if stream == "liquid":
        return replace(pr, T=T, P=P, feed=eq.Amounts(flows), phases=pr.phases[:1])
    vapor = replace(pr.phases[1], composition_guess=[flows[j] / sum(flows.values()) for j in MEA[:3]])
    return replace(pr, T=T, P=P, feed=eq.Amounts(flows), phases=[vapor], reactions=[], neutral_reference=None)


@dataclass
class Anchor:
    model: Any
    problem: Any
    feed: dict[str, float]
    liquid: dict[str, float]
    vapor: dict[str, float]
    volume: float
    vapor_rate: float
    enthalpy: float
    duty: float

    def valves(self, g: Any, t: float, e: int) -> Any:
        ratio = (g.pressure / u.Pa - DOWNSTREAM) / (P0 - DOWNSTREAM)
        return (
            g.outlet_rate["liquid"] == g.phase_amount["liquid"] / (TAU * u.s),
            g.outlet_rate["vapor"] == self.vapor_rate * ratio * u.mol / u.s,
        )


def _anchor(spectator: bool = False) -> Anchor:
    if spectator:
        model, pr, liquid, vapor = _spectator_case()
    else:
        model, target = mea_reference()
        pr = target(R_Q0)
        liquid = dict(zip(MEA[:3], LIQ_CONTROLS, strict=True))
        vapor = dict(zip(MEA[:3], VAP_CONTROLS, strict=True))
    feed = {j: liquid.get(j, 0) + vapor.get(j, 0) for j in MEA}
    state = _solve(model, pr)
    volume = state.system_property(eq.compile_problem(model, pr), K.SystemVolume).value
    H = _direct_system_enthalpy(model, pr, state)
    liq = _stream(pr, "liquid", T_LIQ_IN, P0, liquid)
    vap = _stream(pr, "vapor", T_VAP_IN, P0, vapor)
    lin = _solve(model, liq)
    duty = H - _direct_system_enthalpy(model, liq, lin) - _direct_system_enthalpy(model, vap, _solve(model, vap))
    if not spectator:
        liquid = dict(zip(MEA, _species_moles(lin), strict=True))
    return Anchor(model, pr, feed, liquid, vapor, TAU * volume, state.amounts[1], H, duty)


@pytest.fixture(scope="module")
def mea() -> Anchor:
    return _anchor()


def _unit(
    v: Anchor,
    times: Any = (0, 5),
    *,
    stages: int = 1,
    tu: Any = u.s,
    scale: float = 1,
    mass: bool = False,
    side: bool = False,
    **options: Any,
) -> tuple[Any, Any]:
    m = p.ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=True, time_set=[t / p.value(u.convert(1 * tu, u.s)) for t in times], time_units=tu)
    cfg = {}
    mw = consistent_mea_masses() if mass else {}
    for s, ids, direction in (("liquid", MEA, FlowDirection.forward), ("vapor", MEA[:3], FlowDirection.backward)):
        params = FluidStreamParameters(
            phase="Phase" + s,
            phase_kind=s,
            components=ids,
            flow_basis=MaterialFlowBasis.mass if mass else MaterialFlowBasis.molar,
        )
        m.fs.add_component("params_" + s, params)
        cfg[s] = {
            "property_package": params,
            "has_energy_balance": False,
            "has_pressure_balance": False,
            "flow_direction": direction,
            "side_streams": [1] if side and s == "liquid" else None,
        }
    unit = m.fs.unit = MSContactor(streams=cfg, number_of_finite_elements=stages, dynamic=False, has_holdup=False)
    for s, feed, T in (("liquid", v.liquid, T_LIQ_IN), ("vapor", v.vapor, T_VAP_IN)):
        for st in getattr(unit, s + "_inlet_state").values():
            st.temperature.fix(T)
            st.pressure.fix(P0)
            for j in st.flow:
                st.flow[j].fix(scale * feed.get(j, 0) * mw.get(j, 1))
    args = {
        "model": v.model,
        "problem": v.problem,
        "temperature": T0,
        "pressure": P0,
        "energy": True,
        "volume": v.volume * scale,
        "initial_holdup": {j: TAU * x * scale for j, x in v.feed.items()},
        "counter_ion": OH,
        "identity_component": AMINE,
        "minimum_gap": 0.01,
        "continuation": CONTINUATION,
        "engine_phases": {"liquid": "L", "vapor": "V"},
        "molar_masses": mw or None,
        "outlet_closure": replace(v, vapor_rate=v.vapor_rate * scale).valves,
    }
    return m, args | options


def _run(v: Anchor, **options: Any) -> tuple[Any, Any]:
    m, args = _unit(v, **options)
    adapt_mscontactor(m.fs.unit, **args)
    b = m.fs.unit.equilibrium_dynamics
    if "pressure" in options:
        print("initial pressure error from", options["pressure"], _point(b, 0)[1] - P0)
        assert abs(_point(b, 0)[1] - P0) < 1e-8
    for (t, e), q in b.heat_duty.items():
        q.fix((v.duty + (STEP if t or args.get("initial") == "steady" else 0)) * options.get("scale", 1))
    _discretize(m)
    assert degrees_of_freedom(m) == 0
    assert not [x.name for x in unused_variables_set(m) if not x.fixed]
    result = get_coupled_cyipopt_solver(m).solve(m)
    assert p.check_optimal_termination(result), result.solver
    return m, b


@pytest.mark.parametrize("guess,order", [(43000, "exact"), (46000, "first_order")])
def test_pressure(mea: Anchor, guess: float, order: str) -> None:
    m, b = _run(mea, pressure=guess, derivatives=order)
    _rank_and_units(m, b)
    assert b.inventory_columns == {i: {j: 1} for i, j in enumerate(MEA[:3])}


def _balances(v: Anchor, m: Any, b: Any) -> None:
    """Integrate physical port inventories and fresh single-phase native enthalpies per stage."""
    time, unit = m.fs.time, m.fs.unit
    mw = consistent_mea_masses() if unit.flow_basis == MaterialFlowBasis.mass else {}
    spectator = len(v.problem.reactions) == 4

    def flux(st: Any, stream: str) -> np.ndarray:
        flows = {j: x.value / mw.get(j, 1) for j, x in st.flow.items()}
        pr = _stream(v.problem, stream, st.temperature.value, st.pressure.value, flows)
        h = _direct_system_enthalpy(v.model, pr, _solve(v.model, pr))
        rates = [sum(a * flows.get(j, 0) for j, a in row.items()) for row in INVENTORIES.values()]
        if spectator:
            # One neutral MEAH+ / carbamate pair carries one carbon and two amines.
            rate = flows.get(CARBAMATE, 0)
            rates[0] -= rate
            rates[1] -= 2 * rate
            rates.append(rate)
        return np.array([*rates, h])

    for e in unit.elements:
        residual = np.zeros(len(b.inventory_columns) + 1)
        throughput = np.zeros_like(residual)
        for t in time:
            if t == time.first():
                continue
            dt = p.value(u.convert((t - time.prev(t)) * m.fs.time_units, u.s))
            for s, previous in (("liquid", e - 1), ("vapor", e + 1)):
                inlet = (
                    getattr(unit, s)[t, previous] if previous in unit.elements else getattr(unit, s + "_inlet_state")[t]
                )
                incoming = flux(inlet, s)
                outgoing = flux(getattr(unit, s)[t, e], s)
                residual += dt * (incoming - outgoing)
                throughput[:-1] += dt * incoming[:-1]
                throughput[-1] += dt * (abs(incoming[-1]) + abs(outgoing[-1]))
            q = dt * b.heat_duty[t, e].value
            residual[-1] += q
            throughput[-1] += abs(q)
        residual[:-1] -= [
            p.value(b.material_holdup[time.last(), e, k] - b.material_holdup[0, e, k]) for k in b.inventory_columns
        ]
        residual[-1] -= 1e6 * p.value(b.energy_holdup[time.last(), e] - b.energy_holdup[0, e])
        print("stage", e, "closure mol, J", residual, "fraction", abs(residual) / throughput)
        assert np.all(abs(residual[:-1]) <= 1e-10 * throughput[:-1])
        assert abs(residual[-1]) <= 1e-8 * throughput[-1]


def test_step_and_mechanical_energy(mea: Anchor) -> None:
    paths = []
    for n in (16, 32, 64):
        m, b = _run(mea, times=np.linspace(0, 40, n + 1))
        paths.append(np.array([_point(b, t) for t in range(0, 41, 5)]))
        errors = []
        for t in m.fs.time:
            T, P = _point(b, t)[:2]
            feed = eq.Amounts({j: b.material_holdup[t, 1, k].value for k, j in enumerate(MEA[:3])})
            pr = replace(mea.problem, T=T, P=P, feed=feed)
            state = _solve(mea.model, pr)
            compiled = eq.compile_problem(mea.model, pr)
            V = state.system_property(compiled, K.SystemVolume).value
            H = state.system_property(compiled, K.SystemEnthalpy).value
            U = 1e6 * b.energy_holdup[t, 1].value
            errors.append((abs(V / mea.volume - 1), abs((H - P * V) / U - 1), abs(H / U - 1)))
        print(
            n,
            "steps, max relative V and U error",
            np.max(errors, axis=0)[:2],
            "min without PV",
            np.min(errors, axis=0)[2],
        )
        assert np.all(np.max(errors, axis=0)[:2] <= 1e-8)
        assert np.min(errors, axis=0)[2] > 1e-8
        _balances(mea, m, b)
    _check_refinement(paths)


def test_two_stage_countercurrent(mea: Anchor) -> None:
    # A split and its apparent composition must give the same conserved initial state.
    split = _species_moles(_solve(mea.model, mea.problem))
    holdups = {1: {j: TAU * x for j, x in mea.feed.items()}, 2: dict(zip(MEA, np.array(split) * TAU, strict=True))}
    m, b = _run(mea, times=range(0, 41, 5), stages=2, initial_holdup=holdups)
    for k, x in enumerate(R_Q0[2:]):
        assert b.material_holdup[0, 2, k].value == pytest.approx(TAU * x, rel=1e-10, abs=0)
    _rank_and_units(m, b)
    _balances(mea, m, b)


def test_ports_time_and_scale(mea: Anchor) -> None:
    def path(v: Anchor, **kwargs: Any) -> np.ndarray:
        m, b = _run(v, times=range(0, 41, 5), **kwargs)
        if "mass" in kwargs or "tu" in kwargs:
            _rank_and_units(m, b)
            _balances(v, m, b)
        return np.array([_point(b, t) for t in m.fs.time])

    ref = path(mea)
    apparent = replace(mea, liquid=dict(zip(MEA[:3], LIQ_CONTROLS, strict=True)))
    for other in (
        path(apparent),
        path(mea, mass=True),
        path(mea, tu=u.min, counter_ion=AMINEH),
        path(mea, scale=1e3) / [1, 1, 1e3, 1e3],
    ):
        print("port trajectory max relative error", np.max(abs(other / ref - 1), axis=0))
        np.testing.assert_allclose(other, ref, rtol=1e-8, equal_nan=False)


def test_steady_and_long_time(mea: Anchor) -> None:
    m, steady = _run(mea, initial="steady", temperature=T0 + 0.01)
    ss = _check_steady(m, steady)
    ph = _solve(mea.model, replace(mea.problem, T=eq.Free(T0), P=ss[1], enthalpy_j=mea.enthalpy + STEP))
    print("steady", ss, "PH errors K, relative rates", ss[0] - ph.temperature, ss[2:] / ph.amounts - 1)
    assert abs(ss[0] - ph.temperature) <= 1e-6
    np.testing.assert_allclose(ss[2:], ph.amounts, rtol=1e-8, equal_nan=False)
    grid = [0.0, *np.cumsum(5 * 1.5 ** np.arange(11)).tolist()]
    m, b = _run(mea, times=grid)
    relative = abs((_point(b, grid[-1]) - ss) / (ss - _point(b, 0)))
    print("long response error", relative)
    assert np.all(relative <= 0.001)


def test_spectator(mea: Anchor) -> None:
    v = _anchor(spectator=True)
    paths = []
    for ion in (OH, AMINEH):
        m, b = _run(v, times=range(0, 41, 5), counter_ion=ion)
        _rank_and_units(m, b)
        assert b.inventory_columns == {0: {CO2: 1}, 1: {AMINE: 1}, 2: {MEA[2]: 1}, 3: {AMINEH: 1, CARBAMATE: 1}}
        assert b.material_holdup[0, 1, 3].value == TAU * v.feed[CARBAMATE]
        _balances(v, m, b)
        paths.append([_point(b, t) for t in m.fs.time])
    np.testing.assert_allclose(paths[0], paths[1], rtol=1e-8, equal_nan=False)
    m, args = _unit(v, model=mea.model)
    before = _snapshot(m.fs.unit)
    with pytest.raises(RuntimeError, match="reference_unavailable:system.enthalpy"):
        adapt_mscontactor(m.fs.unit, **args)
    assert _snapshot(m.fs.unit) == before


def test_fixed_unloaded_feed(mea: Anchor) -> None:
    v = replace(mea, liquid=dict(zip(MEA[:3], (0, *LIQ_CONTROLS[1:]), strict=True)))
    m, b = _run(v, times=range(0, 41, 5))
    _balances(v, m, b)
    unit = m.fs.unit
    solver = get_coupled_cyipopt_solver(m)
    inlet = unit.liquid_inlet_state[5]
    inlet.temperature.unfix()
    with pytest.raises(ValueError, match="unfixed"):
        solver.solve(m)
    inlet.temperature.fix()
    inlet.flow[AMINE].fix(0.9)
    with pytest.raises(ValueError, match="differs from attached"):
        solver.solve(m)
    inlet.flow[AMINE].fix(v.liquid[AMINE])
    b.stage[5, 1].material_balance[1].deactivate()
    with pytest.raises(ValueError, match="inactive"):
        solver.solve(m)
    assert not b.stage[5, 1].material_balance[1].active
    m.fs.time.add(2)
    with pytest.raises(ValueError, match="grid changed"):
        solver.solve(m)


def test_admission(mea: Anchor) -> None:
    m, args = _unit(mea)
    n = args["initial_holdup"]
    rx = mea.problem.reactions
    _refuse(m, args | {"reaction_keys": {}}, "reaction_keys")
    _refuse(m, args | {"counter_ion": None}, "counter_ion")
    _refuse(m, args | {"problem": replace(mea.problem, reactions=[])}, "neutral species")
    _refuse(m, args | {"problem": replace(mea.problem, reactions=[*rx, rx[0]])}, "Dependent reactions")
    _refuse(*_unit(mea, stages=2, initial_holdup={1: n, 2: n | {CO2: 0}}), "strictly positive")
    _refuse(m, args | {"initial_holdup": n | {OH: -1}}, "nonnegative")
    _refuse(m, args | {"initial_holdup": n | {CARBAMATE: 1}, "charge_tolerance": 1}, "Negative eliminated")
    imbalance = n | {AMINEH: 1, OH: 1.000001}
    _refuse(m, args | {"initial_holdup": imbalance, "charge_tolerance": 1e-8}, "Charge imbalance")
    _refuse(*_unit(mea, side=True), "liquid side feeds")
    _refuse(*_unit(mea, mass=True, molar_masses=None), "does not conserve mass")
    for guess in (40000, 47000):
        before = _snapshot(m.fs.unit)
        with pytest.raises(RuntimeError, match="phase_boundary_not_differentiable"):
            adapt_mscontactor(m.fs.unit, **(args | {"pressure": guess}))
        assert _snapshot(m.fs.unit) == before
    m.fs.unit.liquid_inlet_state[5].pressure.unfix()
    _refuse(m, args, "pressure must be fixed")


@pytest.mark.parametrize("initial", ["state", "steady"])
def test_rank_and_loaded_solution_rollback(mea: Anchor, initial: str) -> None:
    m, args = _unit(mea, initial=initial, pressure=43000)
    outlet = m.fs.unit.liquid[0, 1]
    m.level = p.Var(units=u.mol)
    results = SolverResults()
    solution = results.solution.add()
    solution._cuid = False
    for var, value in ((outlet.temperature, T0), (outlet.pressure, P0), (m.level, 410)):
        solution.variable[var.name] = {"Value": value}
    m.solutions.load_from(results)

    def level(g: Any, t: float, e: int) -> Any:
        return g.phase_amount["liquid"] == m.level, mea.valves(g, t, e)[1]

    def rates(g: Any, t: float, e: int) -> Any:
        return g.outlet_rate["liquid"] == m.level / (TAU * u.s), g.outlet_rate["vapor"] == mea.vapor_rate * u.mol / u.s

    _refuse(m, args | {"outlet_closure": level}, "level: algebraic rank")
    if initial == "steady":
        _refuse(m, args | {"outlet_closure": rates}, "rates: steady rank")
    assert not m.level.fixed and not m.level.stale
    assert not outlet.temperature.stale and not outlet.pressure.stale
    outlet.temperature.set_value(T0 + 1)
    assert m.level.stale and outlet.pressure.stale
