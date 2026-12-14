"""Design v3 S4c-1: the nonreactive non-isothermal MSContactor on the water/isobutanol LLE record.

The Engine record is ``equilibrium_cases.liquids()`` (constant ideal-gas Cp, so total calorics
exist). Every check recomputes enthalpies from the Engine directly: row-1 molar enthalpy
(``pressure_actions`` TotalEnthalpy) at each stream's own T, P and composition, and the
equilibrium SystemEnthalpy from ``solve_equilibrium`` + ``solved_state_actions``.
"""

from dataclasses import replace
from typing import Any

import epcsaft as engine
import numpy as np
import pyomo.environ as p  # type: ignore[import-untyped]
import pytest
from engine_inputs import direct
from epcsaft import GAS_CONSTANT_J_PER_MOL_K, regression
from epcsaft import equilibrium as eq
from equilibrium_cases import Case, liquids
from idaes.core import FlowDirection, FlowsheetBlock, MaterialFlowBasis  # type: ignore[import-untyped]
from idaes.core.util import scaling as iscale  # type: ignore[import-untyped]
from idaes.core.util.model_statistics import degrees_of_freedom  # type: ignore[import-untyped]
from idaes.models.unit_models import MSContactor  # type: ignore[import-untyped]
from pyomo.util.check_units import assert_units_consistent  # type: ignore[import-untyped]
from test_mscontactor_flows import FluidStreamParameters

from epcsaft_pse import _capabilities as caps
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
    assert p.value(water) == 0
    assert bool(list(p.expr.identify_variables(water))) == caps.supports_zero_weight_properties()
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


def test_interstage_live_zero_follows_engine_support() -> None:
    case, m = contactor()
    m.fs.unit.organic[0, 2].flow[WATER].set_value(0.0)  # the organic inlet of stage 1
    if caps.supports_zero_weight_properties():
        attach(case, m)
        solve(m)
        assert m.fs.unit.organic[0, 2].flow[WATER].value > 0
        return
    with pytest.raises(ValueError, match=r"water is initialized at 0.*G1, tannerpolley/epcsaft#516"):
        attach(case, m)


def test_reactive_stages_require_phase_enthalpy_and_calorics() -> None:
    from test_mscontactor import attach as attach_reactive
    from test_mscontactor import contactor as reactive_contactor

    case, m = reactive_contactor(1)
    if caps.supports_phase_enthalpy():
        with pytest.raises(RuntimeError, match="missing_thermochemistry"):
            attach_reactive(case, m, energy=True)
        return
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


def test_electrolyte_inlet_zero_ion_with_live_ion() -> None:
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
    def inlet() -> Any:
        return _inlet_enthalpy(
            m.fs.stage,
            "aq_inlet_enthalpy",
            st,
            "Aq",
            model,
            dict(zip(names, names, strict=True)),
            "chloride-anion",
        )

    if caps.supports_zero_weight_properties():
        st.flow["potassium-cation"].unfix()
        assert np.isfinite(p.value(inlet()))
        assert st.flow["potassium-cation"].lb is None
    else:
        with pytest.raises(ValueError, match=r"structurally zero ion.*G1, tannerpolley/epcsaft#516"):
            inlet()


def _datum_shifted_liquids() -> tuple[Case, eq.EquilibriumResult]:
    """Shift component reference enthalpies so both 298.15 K equilibrium liquid phases have h = 0 J/mol."""
    base = liquids()
    eq_298 = eq.solve_equilibrium(base.model, base.problem)
    assert eq_298.success and eq_298.phase_count == 2, eq_298.message
    x_mat = np.array([eq_298.phase_mole_fractions(0), eq_298.phase_mole_fractions(1)], dtype=float)
    h_unshifted = np.array([direct(base.model, T_ISO, 1e5, x_mat[i]).results[0].value for i in (0, 1)], dtype=float)
    dh = -np.linalg.solve(x_mat, h_unshifted)
    intervals = [
        [
            engine.IdealInterval(
                150.0,
                350.0,
                True,
                True,
                engine.IdealCorrelation(engine.IdealPolynomial([30.0, 0.0], 300.0, 1000.0 + float(d), 50.0), 1e5),
            )
        ]
        for d in dh
    ]
    shifted_model = engine.Mixture(
        base.model.parameters,
        thermochemistry=engine.ThermochemistryRecord(1e5, intervals),
        active_parameters=[regression.active_parameter(base.model.parameters, "k_ij", (BUTANOL, WATER))],
    )
    for i in (0, 1):
        assert abs(direct(shifted_model, T_ISO, 1e5, x_mat[i]).results[0].value) <= 1e-9
    return replace(base, model=shifted_model), eq_298


def test_enthalpy_datum_shift_preserves_adiabatic_solution_and_locked_scales() -> None:
    base_case, m_ref = contactor()
    ad_ref = attach(base_case, m_ref)
    solve(m_ref)
    ref_balances = stage_balances(base_case, m_ref.fs.unit, ad_ref.stages)

    shifted_case, eq_298 = _datum_shifted_liquids()

    # 1. Three-stage 298.15/318.15 K cascade: live interstage molar enthalpies and interior stage system
    # enthalpy start near 0 at 298.15 K; repeated calculate_scaling_factors and +2.0 K perturbation must hold.
    _, m_3s = contactor()
    ad_3s = attach(shifted_case, m_3s)
    mid_inlet = ad_3s.stages[0, 1].organic_inlet_enthalpy
    assert abs(p.value(mid_inlet.outputs["molar_enthalpy", None])) <= 1e-9
    assert iscale.get_scaling_factor(mid_inlet.outputs["molar_enthalpy", None]) == pytest.approx(
        1.0 / (GAS_CONSTANT_J_PER_MOL_K * T_ISO), rel=1e-12
    )
    st2 = ad_3s.stages[0, 2]
    assert abs(p.value(st2.system_enthalpy)) <= 1e-9
    n_st2 = sum(p.value(w) for w in st2.equilibrium._composition.weights.values())
    expected_st2_scale = 1.0 / (n_st2 * GAS_CONSTANT_J_PER_MOL_K * T_ISO)
    assert iscale.get_scaling_factor(st2.system_enthalpy) == pytest.approx(expected_st2_scale, rel=1e-12)
    assert iscale.get_scaling_factor(st2.heat_duty) == pytest.approx(expected_st2_scale, rel=1e-12)

    saved_scales: dict[int, tuple[float | None, float | None]] = {}
    for stage in ad_3s.stages.values():
        for blk, key in (
            (stage.aqueous_inlet_enthalpy, ("molar_enthalpy", None)),
            (stage.organic_inlet_enthalpy, ("molar_enthalpy", None)),
            (stage.equilibrium, ("system_enthalpy", None)),
        ):
            var, row = blk.outputs[key], blk.output_constraints[key]
            saved_scales[id(blk)] = (iscale.get_scaling_factor(var), iscale.get_scaling_factor(row))

    iscale.calculate_scaling_factors(m_3s)
    for e in m_3s.fs.unit.elements:
        m_3s.fs.unit.aqueous[0, e].temperature.set_value(T_ISO + 2.0)
        m_3s.fs.unit.organic[0, e].temperature.set_value(T_ISO + 2.0)
    iscale.calculate_scaling_factors(m_3s)

    for stage in ad_3s.stages.values():
        for blk, key in (
            (stage.aqueous_inlet_enthalpy, ("molar_enthalpy", None)),
            (stage.organic_inlet_enthalpy, ("molar_enthalpy", None)),
            (stage.equilibrium, ("system_enthalpy", None)),
        ):
            var, row = blk.outputs[key], blk.output_constraints[key]
            assert (iscale.get_scaling_factor(var), iscale.get_scaling_factor(row)) == saved_scales[id(blk)]
            assert iscale.get_scaling_factor(row) == 1.0

    solve(m_3s)
    shifted_balances = stage_balances(shifted_case, m_3s.fs.unit, ad_3s.stages)
    for e, ref_b, sh_b in zip(m_3s.fs.unit.elements, ref_balances, shifted_balances, strict=True):
        assert sh_b["T"] == pytest.approx(ref_b["T"], abs=1e-8)
        n_stage = sum(p.value(w) for w in ad_3s.stages[0, e].equilibrium._composition.weights.values())
        thermal = n_stage * GAS_CONSTANT_J_PER_MOL_K * sh_b["T"]
        assert abs(sh_b["H_sys"] - sh_b["H_out"]) <= 1e-8 * max(abs(sh_b["H_out"]), thermal)
        assert abs(sh_b["H_in"] + sh_b["Q"] - sh_b["H_out"]) <= 1e-8 * max(abs(sh_b["H_out"]), thermal)

    # 2. Equilibrium 298.15 K feeds at the zero-enthalpy datum (+0.5 K start): H_in and H_sys remain near 0
    # both at attachment and at the converged 298.15 K solution, matching the unshifted equilibrium hold.
    solutions = []
    for case_variant in (base_case, shifted_case):
        _, m_eq = contactor()
        for s, p_idx in ((ORG, 0), (AQ, 1)):
            inlet = getattr(m_eq.fs.unit, s + "_inlet_state")[0]
            inlet.temperature.fix(T_ISO)
            for k, comp in enumerate((WATER, BUTANOL)):
                n_eq = eq_298.amounts[p_idx] * eq_298.phase_mole_fractions(p_idx)[k]
                inlet.flow[comp].fix(n_eq)
                for st in getattr(m_eq.fs.unit, s).values():
                    st.flow[comp].set_value(n_eq)
        ad_eq = attach(case_variant, m_eq)
        for e in m_eq.fs.unit.elements:
            m_eq.fs.unit.aqueous[0, e].temperature.set_value(T_ISO + 0.5)
            m_eq.fs.unit.organic[0, e].temperature.set_value(T_ISO + 0.5)
        iscale.calculate_scaling_factors(m_eq)
        iscale.calculate_scaling_factors(m_eq)
        solve(m_eq)
        solutions.append((ad_eq, stage_balances(case_variant, m_eq.fs.unit, ad_eq.stages)))

    (_, eq_ref_b), (ad_zero, eq_zero_b) = solutions
    for e, rb, zb in zip(range(1, STAGES + 1), eq_ref_b, eq_zero_b, strict=True):
        assert zb["T"] == pytest.approx(T_ISO, abs=1e-8)
        assert zb["T"] == pytest.approx(rb["T"], abs=1e-8)
        assert abs(zb["H_sys"]) <= 1e-7
        n_stage = sum(p.value(w) for w in ad_zero.stages[0, e].equilibrium._composition.weights.values())
        thermal = n_stage * GAS_CONSTANT_J_PER_MOL_K * zb["T"]
        assert abs(zb["H_in"] + zb["Q"] - zb["H_out"]) <= 1e-8 * thermal

    # 3. Mass-basis stage with aqueous side feed at the zero-enthalpy datum uses actual stage mol/s (inlet + side).
    comps = (WATER, BUTANOL)
    mw = dict(zip(comps, shifted_case.model.parameters.molar_masses, strict=True))
    m_mass = p.ConcreteModel()
    m_mass.fs = FlowsheetBlock(dynamic=False)
    m_mass.fs.ap = FluidStreamParameters(phase="Aq", flow_basis=MaterialFlowBasis.mass, components=comps)
    m_mass.fs.op = FluidStreamParameters(phase="Org", flow_basis=MaterialFlowBasis.mass, components=comps)
    m_mass.fs.unit = MSContactor(
        number_of_finite_elements=1,
        streams={
            AQ: {"property_package": m_mass.fs.ap, "has_energy_balance": False, "has_pressure_balance": True, "side_streams": [1]},
            ORG: {"property_package": m_mass.fs.op, "has_energy_balance": False, "has_pressure_balance": False, "flow_direction": FlowDirection.backward},
        },
    )
    for st, frac, p_idx, fix_p in (
        (m_mass.fs.unit.aqueous_inlet_state[0], 0.75, 1, True),
        (m_mass.fs.unit.aqueous_side_stream_state[0, 1], 0.25, 1, False),
        (m_mass.fs.unit.organic_inlet_state[0], 1.0, 0, True),
    ):
        st.temperature.fix(T_ISO)
        if fix_p:
            st.pressure.fix(1e5)
        for k, comp in enumerate(comps):
            st.flow[comp].fix(frac * eq_298.amounts[p_idx] * eq_298.phase_mole_fractions(p_idx)[k] * mw[comp])
    for s, p_idx in ((ORG, 0), (AQ, 1)):
        for k, comp in enumerate(comps):
            getattr(m_mass.fs.unit, s)[0, 1].flow[comp].set_value(
                eq_298.amounts[p_idx] * eq_298.phase_mole_fractions(p_idx)[k] * mw[comp]
            )
    ad_mass = attach(shifted_case, m_mass)
    assert degrees_of_freedom(m_mass) == 0
    expected_n_mol = sum(eq_298.amounts)
    assert iscale.get_scaling_factor(ad_mass.stages[0, 1].system_enthalpy) == pytest.approx(
        1.0 / (expected_n_mol * GAS_CONSTANT_J_PER_MOL_K * T_ISO), rel=1e-12
    )
    m_mass.fs.unit.aqueous[0, 1].temperature.set_value(T_ISO + 0.5)
    m_mass.fs.unit.organic[0, 1].temperature.set_value(T_ISO + 0.5)
    iscale.calculate_scaling_factors(m_mass)
    solve(m_mass)
    assert float(p.value(m_mass.fs.unit.aqueous[0, 1].temperature)) == pytest.approx(T_ISO, abs=1e-8)
