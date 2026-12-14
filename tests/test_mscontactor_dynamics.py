"""P11a checks and numerical budgets from epcsaft#476, comment 7669924906."""

from dataclasses import dataclass, replace
from typing import Any

import epcsaft as engine
import numpy as np
import pyomo.environ as p  # type: ignore[import-untyped]
import pytest
from engine_inputs import packet_root
from epcsaft import equilibrium as eq
from equilibrium_cases import Case, liquids, reacting
from idaes.core import FlowDirection, FlowsheetBlock, MaterialFlowBasis  # type: ignore[import-untyped]
from idaes.core.util import scaling as isc  # type: ignore[import-untyped]
from idaes.core.util.model_statistics import degrees_of_freedom, unused_variables_set  # type: ignore[import-untyped]
from idaes.models.unit_models import MSContactor  # type: ignore[import-untyped]
from pyomo.opt import SolverResults  # type: ignore[import-untyped]
from pyomo.util.check_units import assert_units_consistent  # type: ignore[import-untyped]
from test_conserved_properties import vlse
from test_mscontactor_flows import C1C2, FluidStreamParameters, FluidStreamStateData
from test_mscontactor_solids import _snapshot

from epcsaft_pse import _capabilities as caps
from epcsaft_pse import (
    adapt_mscontactor,
    check_dynamic_contactor,
    get_coupled_cyipopt_solver,
    mscontactor_reactions,
)

u = p.units
K = eq.SolvedStateObservableKind


def _flash(case: Case, **kwargs: Any) -> Any:
    result = eq.solve_equilibrium(case.model, replace(case.problem, **kwargs))
    assert result.success, result.message
    return result


def _enthalpy(model: Any, kind: str, T: float, P: float, flows: Any) -> float:
    n = sum(flows)
    action = model.pressure_actions(
        T,
        P,
        x=[v / n for v in flows],
        phase=kind,
        directions=[engine.PressureActionDirection(composition=[0.0, 0.0])],
        observables=[engine.PropertyObservable.TotalEnthalpy],
    )
    return n * action.results[0].value


@dataclass
class Vessel:
    case: Case
    feeds: dict[str, tuple[float, float]]
    kinds: dict[str, str]
    downstream: float
    volume: float
    rates: dict[str, float]
    enthalpy: float
    duty: float

    def valves(self, g: Any, t: float, e: int) -> Any:
        a, b = self.feeds
        assert isinstance(self.case.problem.P, float)
        ratio = (g.pressure / u.Pa - self.downstream) / (self.case.problem.P - self.downstream)
        return (
            g.outlet_rate[a] == g.phase_amount[a] / (50 * u.s),
            g.outlet_rate[b] == self.rates[b] * ratio * u.mol / u.s,
        )


@pytest.fixture(params=["LL", "VL"])
def vessel(request: Any) -> Vessel:
    if request.param == "LL":
        case = liquids()
        feeds = {"aqueous": (1.3, 0.01), "organic": (0.1, 0.59)}
        downstream = 5e4
    else:
        params = engine.Parameters.from_packets(packet_root(), [("gross-2001-methane-ethane/3", C1C2)])
        cp = engine.IdealPolynomial([40, 0], 300, 1000, 50)
        iv = engine.IdealInterval(150, 350, True, True, engine.IdealCorrelation(cp, 1e5))
        model = engine.Mixture(params, thermochemistry=engine.ThermochemistryRecord(1e5, [[iv], [iv]]))
        phases = [
            eq.Phase("L", kind="liquid", support=C1C2, composition_guess=(0.3, 0.7)),
            eq.Phase("V", kind="vapor", support=C1C2, composition_guess=(0.88, 0.12)),
        ]
        feed = dict.fromkeys(C1C2, 0.5)
        case = Case(
            model,
            eq.Problem(T=200.0, P=2e6, phases=phases, feed=eq.Amounts(feed)),
            feed,
            {"identity_component": "ethane", "minimum_gap": 0.05},
        )
        feeds = {"L": (0.15, 0.85), "V": (0.85, 0.15)}
        downstream = 1.5e6
    pr: Any = replace(case.problem, feed=eq.Amounts({j: 100 * x for j, x in case.feed.items()}))
    case.problem = pr
    state = _flash(case)
    compiled = eq.compile_problem(case.model, pr)
    V = state.system_property(compiled, K.SystemVolume).value
    H = state.system_property(compiled, K.SystemEnthalpy).value
    rates = {ph.name: n / 50 for ph, n in zip(pr.phases, state.amounts, strict=True)}
    kinds = {ph.name: ph.kind for ph in pr.phases}
    hin = sum(_enthalpy(case.model, kinds[s], pr.T, pr.P, f) for s, f in feeds.items())
    return Vessel(case, feeds, kinds, downstream, V, rates, H / 50, H / 50 - hin)


def _unit(
    v: Vessel,
    times: Any = (0.0, 5.0, 10.0),
    *,
    stages: int = 1,
    mass: bool = False,
    tu: Any = u.s,
    scale: float = 1.0,
    pressure: bool = False,
    package: bool = False,
    dynamic: bool = False,
) -> tuple[Any, Any]:
    case = v.case
    pr: Any = case.problem
    m = p.ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=True, time_set=[t / p.value(u.convert(1 * tu, u.s)) for t in times], time_units=tu)
    cfg = {}
    for i, s in enumerate(v.feeds):
        params = FluidStreamParameters(
            phase="Phase" + s,
            phase_kind=v.kinds[s],
            components=list(case.feed),
            flow_basis=MaterialFlowBasis.mass if mass else MaterialFlowBasis.molar,
        )
        m.fs.add_component("params_" + s, params)
        cfg[s] = {
            "property_package": params,
            "has_energy_balance": False,
            "has_pressure_balance": pressure,
            "flow_direction": FlowDirection.backward if i else FlowDirection.forward,
            "side_streams": [1] if stages == 2 and not i else None,
        }
    rxns = mscontactor_reactions(pr, phases={s: "Phase" + s for s in v.feeds}) if package else None
    unit = m.fs.unit = MSContactor(
        streams=cfg, number_of_finite_elements=stages, dynamic=dynamic, has_holdup=dynamic, heterogeneous_reactions=rxns
    )
    mw = case.model.parameters.molar_masses
    for s, f in v.feeds.items():
        for label in ("inlet", "side_stream"):
            for st in getattr(unit, s + "_" + label + "_state", {}).values():
                side = label == "side_stream"
                for i, (j, n) in enumerate(zip(case.feed, (0.2, 0.02) if side else f, strict=True)):
                    st.flow[j].fix(n * scale * (mw[i] if mass else 1))
                st.temperature.fix(pr.T + (5 if side else 0))
                st.pressure.fix(pr.P)
    M = {j: 100 * x * scale for j, x in case.feed.items()}
    args = dict(
        model=case.model,
        problem=pr,
        temperature=pr.T,
        pressure=1.01 * pr.P,
        energy=True,
        initial_holdup=M,
        volume=v.volume * scale,
        outlet_closure=replace(v, rates={s: scale * r for s, r in v.rates.items()}).valves,
        **case.options,
    )
    if stages == 2:
        args.update(
            volume={e: e * v.volume for e in unit.elements},
            initial_holdup={e: {j: e * n for j, n in M.items()} for e in unit.elements},
        )
    return m, args


def _discretize(m: Any, scheme: str = "BACKWARD") -> None:
    time = m.fs.time
    p.TransformationFactory("dae.finite_difference").apply_to(m, wrt=time, nfe=len(time) - 1, scheme=scheme)


def _run(v: Vessel, *, initial: str = "state", derivatives: str = "exact", **kwargs: Any) -> tuple[Any, Any]:
    m, args = _unit(v, **kwargs)
    unit = m.fs.unit
    if initial == "steady":
        # Start the zero-accumulation solve away from the transient's initial state.
        args["temperature"] += 0.01
    adapt_mscontactor(unit, initial=initial, derivatives=derivatives, **args)
    b = unit.equilibrium_dynamics
    for (t, e), q in b.heat_duty.items():
        q.fix((v.duty + (500 if e == 1 and (t or initial == "steady") else 0)) * kwargs.get("scale", 1.0))
    _discretize(m)
    assert degrees_of_freedom(m) == 0
    assert not [x.name for x in unused_variables_set(m) if not x.fixed]
    result = get_coupled_cyipopt_solver(m).solve(m)
    assert p.check_optimal_termination(result), result.solver
    return m, b


def _point(b: Any, t: float, e: int = 1) -> np.ndarray:
    g = b.stage[t, e]
    return np.array([p.value(x) for x in (g.temperature, g.pressure, *g.outlet_rate.values())])


def _rank_and_units(m: Any, b: Any) -> None:
    # Pyomo gives the generated time differences a dimensionless 1/dt.
    disc = {id(b.material_accumulation_disc_eq), id(b.energy_accumulation_disc_eq)}
    for row in m.component_data_objects(p.Constraint, active=True):
        if id(row.parent_component()) not in disc:
            assert_units_consistent(row)
    jac, nlp = isc.get_jacobian(m)
    rank = np.linalg.matrix_rank(jac.toarray())
    assert jac.shape[0] == jac.shape[1] == rank
    states = {id(b.material_holdup), id(b.energy_holdup)}
    rows = [i for i, c in enumerate(nlp.get_pyomo_constraints()) if id(c.parent_component()) not in disc]
    cols = [i for i, x in enumerate(nlp.get_pyomo_variables()) if id(x.parent_component()) not in states]
    # Without time-difference rows the matrix consists of independent algebraic blocks, one per time.
    algebraic = np.linalg.matrix_rank(jac[rows, :][:, cols].toarray())
    print("full and algebraic ranks", rank, algebraic)
    assert len(rows) == len(cols) == algebraic


def _balances(v: Vessel, m: Any, b: Any) -> None:
    unit = m.fs.unit
    time = m.fs.time
    ids = v.case.model.component_ids
    residual = np.zeros(len(ids) + 1)
    throughput = np.zeros_like(residual)
    mw = np.array(v.case.model.parameters.molar_masses) if unit.flow_basis == MaterialFlowBasis.mass else 1.0
    for t in time:
        if t == time.first():
            continue
        dt = p.value(u.convert((t - time.prev(t)) * m.fs.time_units, u.s))
        for i, s in enumerate(v.feeds):
            end = unit.elements.first() if i else unit.elements.last()
            boundary = [(getattr(unit, s + "_inlet_state")[t], 1), (getattr(unit, s)[t, end], -1)]
            if hasattr(unit, s + "_side_stream_state"):
                boundary.append((getattr(unit, s + "_side_stream_state")[t, 1], 1))
            for st, sign in boundary:
                flows = np.array([p.value(st.flow[j]) for j in ids]) / mw
                h = _enthalpy(v.case.model, v.kinds[s], p.value(st.temperature), p.value(st.pressure), flows)
                terms = dt * np.array([*flows, h])
                residual += sign * terms
                if sign > 0:
                    throughput[:-1] += terms[:-1]
                throughput[-1] += abs(terms[-1])
        for e in unit.elements:
            q = dt * p.value(b.heat_duty[t, e])
            residual[-1] += q
            throughput[-1] += abs(q)
    for e in unit.elements:
        residual[:-1] -= [p.value(b.material_holdup[time.last(), e, j] - b.material_holdup[0, e, j]) for j in ids]
        residual[-1] -= 1e6 * p.value(b.energy_holdup[time.last(), e] - b.energy_holdup[0, e])
    print("closure mol, J", residual, "inflow mol, summed |J|", throughput)
    assert np.all(abs(residual[:-1]) <= 1e-10 * throughput[:-1])
    assert abs(residual[-1]) <= 1e-8 * throughput[-1]


def test_countercurrent_side_feed(vessel: Vessel) -> None:
    m, b = _run(vessel, stages=2, times=range(0, 41, 5))
    _rank_and_units(m, b)
    _balances(vessel, m, b)


def _check_refinement(paths: list[np.ndarray]) -> None:
    coarse, medium, fine = paths
    extrapolated = 2 * fine - medium
    error = np.max(abs(fine - extrapolated), axis=0) / abs(extrapolated[-1] - extrapolated[0])
    ratio = np.max(abs(coarse - medium), axis=0) / np.max(abs(medium - fine), axis=0)
    print("64 steps", fine[-1], "path errors", error, "ratios", ratio)
    assert np.all((1.7 <= ratio) & (ratio <= 2.3))
    assert np.all(error <= 0.01)


def test_path_and_uv(vessel: Vessel) -> None:
    v = vessel
    paths = []
    for n in (16, 32, 64):
        m, b = _run(v, times=np.linspace(0, 40, n + 1).tolist())
        paths.append(np.array([_point(b, t) for t in range(0, 41, 5)]))
        _balances(v, m, b)
    _check_refinement(paths)
    pr: Any = v.case.problem
    errors = []
    for t in m.fs.time:
        amounts = {j: p.value(b.material_holdup[t, 1, j]) for j in v.case.feed}
        inputs = {"T": eq.Free(pr.T), "P": eq.Free(pr.P), "feed": eq.Amounts(amounts), "volume_m3": v.volume}
        result = _flash(v.case, **inputs, internal_energy_j=1e6 * p.value(b.energy_holdup[t, 1]))
        T, P = _point(b, t)[:2]
        errors.append((abs(result.temperature - T), abs(result.pressure / P - 1)))
    print("UV max K, relative pressure", np.max(errors, axis=0))
    assert np.all(np.max(errors, axis=0) <= [1e-6, 1e-8])
    wrong = _flash(v.case, **inputs, internal_energy_j=1e6 * p.value(b.stage[t, 1].system_enthalpy))
    print("UV without PV, K and relative pressure errors", wrong.temperature - T, wrong.pressure / P - 1)
    assert abs(wrong.temperature - T) > 1e-6 or abs(wrong.pressure / P - 1) > 1e-8


def _check_steady(m: Any, steady: Any) -> np.ndarray:
    jac, _ = isc.get_jacobian(m)
    assert jac.shape[0] == jac.shape[1] == np.linalg.matrix_rank(jac.toarray())
    ss = _point(steady, 0)
    for t in m.fs.time:
        np.testing.assert_allclose(_point(steady, t), ss, rtol=1e-8, equal_nan=False)
        for actual, expected in (
            (steady.material_holdup[t, ...], steady.material_holdup[0, ...]),
            (steady.energy_holdup[t, :], steady.energy_holdup[0, :]),
            (steady.stage[t, 1].phase_comp_amount.values(), steady.stage[0, 1].phase_comp_amount.values()),
        ):
            np.testing.assert_allclose(
                [x.value for x in actual], [x.value for x in expected], rtol=1e-8, equal_nan=False
            )
    return ss


def test_long_time_and_ph(vessel: Vessel) -> None:
    v = vessel
    m, steady = _run(v, initial="steady")
    ss = _check_steady(m, steady)
    pr: Any = v.case.problem
    ph = _flash(
        v.case,
        T=eq.Free(pr.T),
        P=ss[1],
        enthalpy_j=v.enthalpy + 500,
        feed=eq.Amounts({j: 2 * x for j, x in v.case.feed.items()}),
    )
    rates = {f.name: n for f, n in zip(pr.phases, ph.amounts, strict=True)}
    expected = np.array([rates[s] for s in v.feeds])
    print("PH errors K, relative rates", ss[0] - ph.temperature, ss[2:] / expected - 1)
    assert abs(ss[0] - ph.temperature) <= 1e-6
    np.testing.assert_allclose(ss[2:], expected, rtol=1e-8, equal_nan=False)
    grid = [0.0, *np.cumsum(5 * 1.5 ** np.arange(11)).tolist()]
    m, b = _run(v, times=grid)
    relative = abs((_point(b, grid[-1]) - ss) / (ss - _point(b, 0)))
    print("steady", ss, "long response error", relative)
    assert np.all(relative <= 0.001)


def test_ports_time_and_scale(vessel: Vessel) -> None:
    v = vessel

    def path(**kwargs: Any) -> np.ndarray:
        m, b = _run(v, times=range(0, 41, 5), **kwargs)
        if not kwargs or "tu" in kwargs:
            _rank_and_units(m, b)
        if "mass" in kwargs or "tu" in kwargs:
            _balances(v, m, b)
        return np.array([_point(b, t) for t in m.fs.time])

    ref = path()
    np.testing.assert_allclose(path(mass=True), ref, rtol=1e-8, equal_nan=False)
    np.testing.assert_allclose(path(tu=u.min, derivatives="first_order"), ref, rtol=1e-8, equal_nan=False)
    large = path(scale=1e3)
    np.testing.assert_allclose(large, ref * [1, 1, 1e3, 1e3], rtol=1e-8, equal_nan=False)


def _refuse(m: Any, args: Any, message: str) -> None:
    unit = m.fs.unit
    before = _snapshot(unit)
    with pytest.raises(ValueError, match=message):
        adapt_mscontactor(unit, **args)
    assert _snapshot(unit) == before
    assert all(getattr(unit, s + "_material_balance").active for s in unit.streams)


def test_closure_rank_and_rollback(vessel: Vessel) -> None:
    v = vessel
    m, args = _unit(v)
    a, b = v.feeds
    m.level = p.Var(initialize=v.rates[a] * 50, units=u.mol)

    def level(g: Any, t: float, e: int) -> Any:
        return g.phase_amount[a] == m.level, v.valves(g, t, e)[1]

    def rates(g: Any, t: float, e: int) -> Any:
        return [g.outlet_rate[a] == m.level / (50 * u.s), g.outlet_rate[b] == v.rates[b] * u.mol / u.s]

    for initial in ("state", "steady"):
        _refuse(m, dict(args, initial=initial, outlet_closure=level), "level: algebraic rank")
        assert not m.level.fixed
    _refuse(m, dict(args, initial="steady", outlet_closure=rates), "rates: steady rank")
    _refuse(m, dict(args, outlet_closure=lambda *x: rates(*x)[:1]), "two equations")
    _refuse(m, dict(args, outlet_closure=lambda g, t, e: [*rates(g, t, e)[:1], g.outlet_rate[b] >= 0]), "equalities")
    adapt_mscontactor(m.fs.unit, **dict(args, outlet_closure=rates))
    _discretize(m)
    assert not m.level.fixed and degrees_of_freedom(m) == 1
    m.level.fix()
    assert degrees_of_freedom(m) == 0


@pytest.mark.parametrize("initial", ["state", "steady"])
def test_stage_inputs_do_not_determine_initial_rank(vessel: Vessel, initial: str) -> None:
    m, args = _unit(vessel)
    a, b = vessel.feeds

    def level(g: Any, t: float, e: int) -> Any:
        g.level = p.Var(initialize=vessel.rates[a] * 50, units=u.mol)
        return g.phase_amount[a] == g.level, vessel.valves(g, t, e)[1]

    def valves(g: Any, t: float, e: int) -> Any:
        g.multiplier = p.Var(initialize=1)
        rates = {**vessel.rates, b: g.multiplier * vessel.rates[b]}
        return replace(vessel, rates=rates).valves(g, t, e)

    _refuse(m, dict(args, initial=initial, outlet_closure=level), "level: algebraic rank 22/23")
    adapt_mscontactor(m.fs.unit, **dict(args, initial=initial, outlet_closure=valves))
    _discretize(m)
    check_dynamic_contactor(m)
    assert degrees_of_freedom(m) == 3
    assert all(not g.multiplier.fixed for g in m.fs.unit.equilibrium_dynamics.stage.values())


def test_refused_level_keeps_loaded_solution(vessel: Vessel) -> None:
    m, args = _unit(vessel)
    a = next(iter(vessel.feeds))
    outlet = getattr(m.fs.unit, a)[0, 1]
    m.upstream = p.Var()
    initial = SolverResults()
    solution = initial.solution.add()
    solution._cuid = False
    for var, val in ((outlet.temperature, args["temperature"]), (outlet.pressure, args["pressure"]), (m.upstream, 1.5)):
        solution.variable[var.name] = {"Value": val}
    m.solutions.load_from(initial)

    def current_values() -> dict[str, float]:
        saved = SolverResults()
        m.solutions.store_to(saved, skip_stale_vars=True)
        return {k: v["Value"] for k, v in saved.solution[0].variable.items()}

    def level(g: Any, t: float, e: int) -> Any:
        return g.phase_amount[a] == vessel.rates[a] * 50 * u.mol, vessel.valves(g, t, e)[1]

    before = current_values()
    assert len(before) == 3
    _refuse(m, dict(args, outlet_closure=level), "level: algebraic rank 22/23")
    assert current_values() == before
    outlet.temperature.set_value(args["temperature"] + 1)
    assert current_values() == {outlet.temperature.name: args["temperature"] + 1}


def test_admission(vessel: Vessel, monkeypatch: pytest.MonkeyPatch) -> None:
    v = vessel
    m, args = _unit(v)
    _refuse(m, dict(args, energy=False), "energy=True")
    _refuse(m, dict(args, reaction_keys={}), "reaction_keys")
    _refuse(m, dict(args, problem=reacting().problem), "nonreactive")
    solid = vlse(293.15, 5e5)["problem"].solids
    _refuse(m, dict(args, problem=replace(v.case.problem, solids=solid)), "Solid")
    _refuse(m, dict(args, volume=0), "positive")
    _refuse(m, dict(args, initial_holdup={}), "initial_holdup")
    _discretize(m)
    _refuse(m, args, "before discretization")
    _refuse(*_unit(v, pressure=True), "has_pressure_balance")
    _refuse(*_unit(v, package=True), "heterogeneous_reactions")
    # IDAES itself requires this property to construct its per-stream dynamic holdups.
    monkeypatch.setattr(
        FluidStreamStateData, "get_material_density_terms", lambda *x: 1 * u.mol / u.m**3, raising=False
    )
    _refuse(*_unit(v, dynamic=True), "dynamic=False")


def test_grid_and_start_guard(vessel: Vessel) -> None:
    m, args = _unit(vessel)
    adapt_mscontactor(m.fs.unit, **args)
    solver = get_coupled_cyipopt_solver(m)
    with pytest.raises(ValueError, match="BACKWARD"):
        solver.solve(m)
    _discretize(m, "FORWARD")
    with pytest.raises(ValueError, match="BACKWARD"):
        solver.solve(m)
    m, args = _unit(vessel)
    adapt_mscontactor(m.fs.unit, **args)
    p.TransformationFactory("dae.finite_difference").apply_to(m, wrt=m.fs.time, nfe=4, scheme="BACKWARD")
    with pytest.raises(ValueError, match="grid changed"):
        get_coupled_cyipopt_solver(m).solve(m)
    for initial in ("state", "steady"):
        m, args = _unit(vessel)
        adapt_mscontactor(m.fs.unit, initial=initial, **args)
        _discretize(m)
        solver = get_coupled_cyipopt_solver(m)
        b = m.fs.unit.equilibrium_dynamics
        g = b.stage[5, 1]
        for row in (g.closure[1], g.material_balance[1], g.energy_balance, b.energy_accumulation_disc_eq[5, 1]):
            row.deactivate()
            with pytest.raises(ValueError, match="closure|balance"):
                solver.solve(m)
            assert not row.active
            row.activate()
        fixed = (b.energy_holdup if initial == "state" else b.energy_accumulation)[0, 1]
        fixed.fix(fixed.value + 1)
        with pytest.raises(ValueError, match="initial"):
            solver.solve(m)
        fixed.unfix()
        with pytest.raises(ValueError, match="initial"):
            solver.solve(m)


@pytest.mark.parametrize("name", ["material_balance", "closure", "energy_balance"])
def test_deleted_stage_equation_refused_before_solve(vessel: Vessel, name: str) -> None:
    m, args = _unit(vessel)
    adapt_mscontactor(m.fs.unit, **args)
    _discretize(m)
    g = m.fs.unit.equilibrium_dynamics.stage[5, 1]
    if name == "energy_balance":
        g.del_component(name)
    else:
        g.component(name)[1] = p.Constraint.Skip
    with pytest.raises(ValueError, match="closure|balance"):
        get_coupled_cyipopt_solver(m).solve(m)
    if name == "energy_balance":
        assert g.component(name) is None
    else:
        assert 1 not in g.component(name)


@pytest.mark.parametrize("side", [False, True])
def test_only_omitted_inlet_zeros_require_rebuild(vessel: Vessel, side: bool) -> None:
    m, args = _unit(vessel, stages=2 if side else 1)
    stream = next(iter(vessel.feeds))
    unit = m.fs.unit
    state = getattr(unit, stream + "_side_stream_state")[5, 1] if side else getattr(unit, stream + "_inlet_state")[5]
    species = min(vessel.case.feed, key=lambda j: state.flow[j].value)
    flow = state.flow[species]
    nominal = flow.value
    flow.fix(0)
    adapt_mscontactor(unit, **args)
    _discretize(m)
    solver = get_coupled_cyipopt_solver(m)
    check_dynamic_contactor(m)
    flow.fix(nominal)
    if caps.supports_zero_weight_properties():
        check_dynamic_contactor(m)
        assert any(flow is v for c in m.component_data_objects(p.Constraint, active=True)
                   if "enthalpy" in c.name for v in p.expr.identify_variables(c.body))
        return
    with pytest.raises(ValueError, match="rebuild"):
        solver.solve(m)
    flow.fix(0)
    flow.unfix()
    with pytest.raises(ValueError, match="rebuild"):
        solver.solve(m)
