"""Design v3 S4c-1: the nonreactive non-isothermal MSContactor on the water/isobutanol LLE record.

The Engine record is ``equilibrium_cases.liquids()`` (constant ideal-gas Cp, so total calorics
exist). Every check recomputes enthalpies from the Engine directly: row-1 molar enthalpy
(``pressure_actions`` TotalEnthalpy) at each stream's own T, P and composition, and the
equilibrium SystemEnthalpy from ``solve_equilibrium`` + ``solved_state_actions``.
"""

from dataclasses import replace
from typing import Any

import epcsaft as engine
import pyomo.environ as p  # type: ignore[import-untyped]
import pytest
from engine_inputs import direct
from epcsaft import equilibrium as eq
from equilibrium_cases import Case, liquids
from idaes.core import FlowDirection, FlowsheetBlock  # type: ignore[import-untyped]
from idaes.core.util.model_statistics import degrees_of_freedom  # type: ignore[import-untyped]
from idaes.models.unit_models import MSContactor  # type: ignore[import-untyped]
from pyomo.util.check_units import assert_units_consistent  # type: ignore[import-untyped]

from epcsaft_pse import adapt_mscontactor, get_coupled_cyipopt_solver
from epcsaft_pse.examples.reactive_sx import StreamParameters

u = p.units
WATER, BUTANOL = "water", "isobutanol"
AQ, ORG = "aqueous", "organic"  # stream names equal the Engine phase names
STAGES = 3
T_AQ, T_ORG, T_ISO = 298.15, 318.15, 298.15


def contactor(organic_feed: tuple[float, float] = (0.01, 0.29)) -> tuple[Case, Any]:
    """Countercurrent stages: aqueous (1.0, 0.01) mol/s at 298.15 K and the organic feed at 318.15 K, 1 bar.

    Interior aqueous states start at the aqueous feed and interior organic states at a water-saturated
    organic (0.25, 0.29) mol/s, so every stage feed starts inside the two-liquid region.
    """
    case = liquids()
    m = p.ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    streams = {}
    for s, phase in ((AQ, "Aq"), (ORG, "Org")):
        props = StreamParameters(phase=phase, components=(WATER, BUTANOL))
        m.fs.add_component(s + "_params", props)
        streams[s] = {
            "property_package": props,
            "has_energy_balance": False,
            "has_pressure_balance": s == AQ,
            "flow_direction": FlowDirection.forward if s == AQ else FlowDirection.backward,
        }
    m.fs.unit = MSContactor(number_of_finite_elements=STAGES, streams=streams)
    for s, feed, seed, temperature in (
        (AQ, (1.0, 0.01), (1.0, 0.01), T_AQ), (ORG, organic_feed, (0.25, 0.29), T_ORG)
    ):
        inlet = getattr(m.fs.unit, s + "_inlet_state")[0]
        for j, n, n0 in zip((WATER, BUTANOL), feed, seed, strict=True):
            inlet.flow[j].fix(n)
            for state in getattr(m.fs.unit, s).values():
                state.flow[j].set_value(n0)
        inlet.temperature.fix(temperature)
        inlet.pressure.fix(1e5)
    return case, m


def attach(case: Case, m: Any, temperature: float = T_ISO, **extra: Any) -> Any:
    return adapt_mscontactor(
        m.fs.unit, model=case.model, problem=case.problem, temperature=temperature, energy=True, **(case.options | extra)
    )


def solve(m: Any) -> None:
    # Enthalpy rows (~7e4 W) reach ~1e-10 W, a few ulps; 1e-8 W is far inside the 1e-8 relative and 1e-6 K
    # (~2e-4 W at the cascade's ~200 W/K) acceptance checks.
    result = get_coupled_cyipopt_solver(m, tol=1e-12, constr_viol_tol=1e-8).solve(m)
    assert result.solver.termination_condition == p.TerminationCondition.optimal, result.solver


def row1(model: engine.Mixture, state: Any) -> float:
    """Σ_j n_j h_row1 of one liquid state at its own T, P and composition, W (direct Engine)."""
    n = [p.value(state.flow[j]) for j in (WATER, BUTANOL)]
    x = [v / sum(n) for v in n]
    return sum(n) * direct(model, p.value(state.temperature), p.value(state.pressure), x).results[0].value


def stage_balances(case: Case, unit: Any, stages: Any) -> list[dict[str, float]]:
    """Per stage: T, duty, direct inlet and outlet enthalpies (W) and the ASL stage system enthalpy."""
    rows = []
    for e in unit.elements:
        aq_in = unit.aqueous_inlet_state[0] if e == unit.elements.first() else unit.aqueous[0, e - 1]
        org_in = unit.organic_inlet_state[0] if e == unit.elements.last() else unit.organic[0, e + 1]
        stage = stages[0, e]
        rows.append({
            "T": p.value(unit.aqueous[0, e].temperature),
            "Q": p.value(stage.heat_duty),
            "H_in": row1(case.model, aq_in) + row1(case.model, org_in),
            "H_out": row1(case.model, unit.aqueous[0, e]) + row1(case.model, unit.organic[0, e]),
            "H_sys": p.value(stage.system_enthalpy),
        })
    return rows


def test_nonreactive_two_liquid_system_enthalpy_is_the_row1_sum() -> None:
    case = liquids()
    central = eq.solve_equilibrium(case.model, case.problem)
    assert central.success and central.phase_count == 2, central.message
    n_species = len(case.model.component_ids)
    request = eq.SolvedStateActionRequest(
        [eq.SolvedStateObservable(eq.SolvedStateObservableKind.SystemEnthalpy)],
        [eq.SolvedStateActionDirection(0.0, 0.0, [0.0] * n_species, [0.0] * len(case.model.active_parameter_values))],
    )
    (system,) = eq.solved_state_actions(eq.compile_problem(case.model, case.problem), central, request).results
    T, P = case.problem.T, case.problem.P
    assert isinstance(T, float) and isinstance(P, float)
    rows = sum(
        central.amounts[i] * direct(case.model, T, P, central.phase_mole_fractions(i)).results[0].value
        for i in range(2)
    )
    assert system.value == pytest.approx(rows, rel=1e-9, abs=0.0)


def test_adiabatic_three_stage_contactor_closes_every_energy_balance() -> None:
    case, m = contactor()
    adapter = attach(case, m)
    assert degrees_of_freedom(m) == 0
    assert_units_consistent(m)
    solve(m)
    balances = stage_balances(case, m.fs.unit, adapter.stages)
    for b in balances:
        assert b["Q"] == 0.0
        assert b["H_sys"] == pytest.approx(b["H_out"], rel=1e-9, abs=0.0)  # G3 at the solved stage
        assert abs(b["H_in"] + b["Q"] - b["H_out"]) <= 1e-8 * abs(b["H_out"])
    # The warm organic feed heats the cascade toward the organic end.
    temperatures = [b["T"] for b in balances]
    assert T_AQ < temperatures[0] < temperatures[-1] < T_ORG
    print("S4c-1 adiabatic T, relative closure", temperatures,
          [abs(b["H_in"] + b["Q"] - b["H_out"]) / abs(b["H_out"]) for b in balances])


def test_isothermal_duties_reproduce_the_isothermal_temperatures() -> None:
    case, m = contactor()
    adapter = attach(case, m)
    for e in m.fs.unit.elements:
        m.fs.unit.aqueous[0, e].temperature.fix(T_ISO)
        adapter.stages[0, e].heat_duty.unfix()
    assert degrees_of_freedom(m) == 0
    solve(m)
    duties = {e: p.value(adapter.stages[0, e].heat_duty) for e in m.fs.unit.elements}
    assert duties[m.fs.unit.elements.last()] < 0  # the stage the 318.15 K organic feed enters is cooled

    case, m = contactor()
    adapter = attach(case, m, temperature=305.0)
    for e, q in duties.items():
        adapter.stages[0, e].heat_duty.fix(q)
    assert degrees_of_freedom(m) == 0
    solve(m)
    errors = [abs(p.value(m.fs.unit.aqueous[0, e].temperature) - T_ISO) for e in m.fs.unit.elements]
    print("S4c-1 isothermal duties, T errors", duties, errors)
    assert max(errors) <= 1e-6


def test_structural_zero_feed_solves_with_live_inlet_temperature_and_pressure() -> None:
    case, m = contactor(organic_feed=(0.0, 0.3))
    unit = m.fs.unit
    feed = unit.organic_inlet_state[0]
    adapter = attach(case, m)
    entry = adapter.stages[0, unit.elements.last()]
    water = entry.organic_inlet_enthalpy._composition.weights[WATER]
    assert p.value(water) == 0 and not list(p.expr.identify_variables(water))  # a constant, not a coordinate
    # Swap the fresh organic T and P for a stage temperature and a pressure equality, so both stay live.
    feed.temperature.unfix()
    feed.pressure.unfix()
    unit.aqueous[0, unit.elements.last()].temperature.fix(305.0)
    m.fs.same_feed_pressure = p.Constraint(expr=feed.pressure == unit.aqueous_inlet_state[0].pressure)
    assert degrees_of_freedom(m) == 0
    solve(m)
    for b in stage_balances(case, unit, adapter.stages):
        assert abs(b["H_in"] + b["Q"] - b["H_out"]) <= 1e-8 * abs(b["H_out"])
    assert p.value(feed.pressure) == pytest.approx(1e5, rel=1e-12)
    print("S4c-1 structural-zero organic feed T", p.value(feed.temperature))


def test_a_present_free_species_at_zero_is_refused() -> None:
    case, m = contactor()
    m.fs.unit.organic[0, 2].flow[WATER].set_value(0.0)  # the organic inlet of stage 1
    with pytest.raises(ValueError, match=r"water is initialized at 0.*G1, tannerpolley/epcsaft#516"):
        attach(case, m)


def test_reactive_stages_are_refused() -> None:
    from test_mscontactor import attach as attach_reactive
    from test_mscontactor import contactor as reactive_contactor

    case, m = reactive_contactor(1)
    with pytest.raises(ValueError, match="nonreactive stages only"):
        attach_reactive(case, m, energy=True)


def test_a_record_without_thermochemistry_is_refused() -> None:
    case, m = contactor()
    bare = replace(case, model=engine.Mixture(case.model.parameters))
    with pytest.raises(RuntimeError, match="missing_thermochemistry"):
        attach(bare, m)


def test_first_order_energy_contactor_solves_with_coupled_solver() -> None:
    case, m = contactor()
    adapter = attach(case, m, derivatives="first_order")
    for stage in adapter.stages.values():
        assert stage.aqueous_inlet_enthalpy.config.derivatives == "first_order"
        assert stage.organic_inlet_enthalpy.config.derivatives == "first_order"
    assert degrees_of_freedom(m) == 0
    solve(m)
    for b in stage_balances(case, m.fs.unit, adapter.stages):
        assert abs(b["H_in"] + b["Q"] - b["H_out"]) <= 1e-8 * abs(b["H_out"])


def test_electrolyte_inlet_refuses_structural_zero_ion_with_live_ion() -> None:
    from engine_inputs import packet_root

    from epcsaft_pse.mscontactor import _inlet_enthalpy

    names = ("water", "sodium-cation", "potassium-cation", "chloride-anion")
    params = engine.Parameters.from_packets(packet_root(), [("held-2014-strategy2/2", names)])
    form = engine.IdealPolynomial([30, 0], 300, 1000, 50)
    interval = engine.IdealInterval(150, 350, True, True, engine.IdealCorrelation(form, 1e5))
    model = engine.Mixture(params, thermochemistry=engine.ThermochemistryRecord(1e5, [[interval] for _ in names]))
    m = p.ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.props = StreamParameters(phase="Aq", components=names)
    m.fs.state = m.fs.props.build_state_block([0], defined_state=False)
    st = m.fs.state[0]
    st.temperature.fix(298.15)
    st.pressure.fix(1e5)
    st.flow["water"].fix(55.5)
    st.flow["sodium-cation"].set_value(1.0)  # live ion
    st.flow["potassium-cation"].fix(0.0)  # structural zero ion
    st.flow["chloride-anion"].set_value(1.0)
    m.fs.stage = p.Block()
    with pytest.raises(ValueError, match=r"structurally zero ion.*G1, tannerpolley/epcsaft#516"):
        _inlet_enthalpy(
            m.fs.stage,
            "aq_inlet_enthalpy",
            st,
            "Aq",
            model,
            dict(zip(names, names, strict=True)),
            "chloride-anion",
        )
