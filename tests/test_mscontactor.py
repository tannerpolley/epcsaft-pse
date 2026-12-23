"""One reactive liquid-liquid contact and a countercurrent cascade on Engine case E4."""

import gc
import subprocess
import sys
import weakref
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pyomo.environ as p  # type: ignore[import-untyped]
import pytest
from epcsaft import Mixture, Parameters
from epcsaft import equilibrium as eq
from epcsaft import regression as reg
from epcsaft.parameters import document_mapping
from equilibrium_cases import D1, Case, T, reacting
from idaes.core import FlowDirection, FlowsheetBlock  # type: ignore[import-untyped]
from idaes.core.solvers import get_solver  # type: ignore[import-untyped]
from idaes.core.util import scaling as iscale  # type: ignore[import-untyped]
from idaes.core.util.model_statistics import degrees_of_freedom  # type: ignore[import-untyped]
from idaes.models.unit_models import MSContactor  # type: ignore[import-untyped]
from prommis.solvent_extraction.solvent_extraction import SolventExtraction  # type: ignore[import-untyped]
from pyomo.util.check_units import assert_units_consistent  # type: ignore[import-untyped]

from epcsaft_pse import (
    adapt_mscontactor,
    get_coupled_cyipopt_solver,
    mscontactor_reactions,
)
from epcsaft_pse.examples.reactive_sx import (
    AQ,
    AQUEOUS_INLET_SHARE,
    ORG,
    REACTION_KEYS,
    StreamParameters,
    StreamStateData,
)
from epcsaft_pse.mscontactor import _imposed_rows

u = p.units


def contactor(
    elements: int,
    settings: dict[str, Any] | None = None,
    *,
    predeclare: bool = False,
    scale: float = 1.0,
    names: tuple[str, str] = (AQ, ORG),
) -> tuple[Case, Any]:
    case = reacting()
    m = p.ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    streams = {}
    for s in names:
        props = StreamParameters(phase="Aq" if s == names[0] else "Org")
        m.fs.add_component(s + "_params", props)
        streams[s] = {
            "property_package": props,
            "has_energy_balance": False,
            "has_pressure_balance": s == names[0],
            "flow_direction": FlowDirection.forward if s == names[0] else FlowDirection.backward,
        } | (settings or {}).get(s, {})
    package = mscontactor_reactions(case.problem, phases={AQ: "Aq", ORG: "Org"}) if predeclare else None
    m.fs.unit = MSContactor(
        number_of_finite_elements=elements, streams=streams, heterogeneous_reactions=package
    )
    for s in streams:
        states = getattr(m.fs.unit, s)
        if not m.fs.unit.config.streams[s].has_feed:
            continue
        inlet = getattr(m.fs.unit, s + "_inlet_state")[0]
        for j, amount in case.feed.items():
            f = AQUEOUS_INLET_SHARE[j]
            n = scale * amount * (f if s == names[0] else 1 - f)
            inlet.flow[j].fix(n)
            for state in states.values():
                state.flow[j].set_value(n)
        inlet.temperature.fix(T if s == names[0] else T + 10)
        inlet.pressure.fix(1e5 if s == names[0] else 1.1e5)
    m.fs.temperature = p.Var(units=u.K, initialize=T)
    m.fs.temperature.fix()
    return case, m


def attach(case: Case, m: Any, **changes: Any) -> Any:
    kwargs = case.options | {"temperature": m.fs.temperature, "reaction_keys": REACTION_KEYS} | changes
    return adapt_mscontactor(m.fs.unit, model=case.model, problem=case.problem, **kwargs)


def solve(m: Any) -> None:
    result = get_coupled_cyipopt_solver(m, tol=1e-12, constr_viol_tol=1e-12).solve(m)
    assert result.solver.termination_condition == p.TerminationCondition.optimal, result.solver


def rank(m: Any) -> tuple[tuple[int, int], int]:
    jac, _ = iscale.get_jacobian(m)
    return jac.shape, int(np.linalg.matrix_rank(jac.toarray()))


def test_e4_contactor() -> None:
    case, m = contactor(1)
    adapter = attach(case, m)
    unit = m.fs.unit
    assert_units_consistent(m)
    assert degrees_of_freedom(m) == 0
    assert np.linalg.matrix_rank(adapter.stoichiometric_submatrix) == 9
    solve(m)
    assert rank(m) == ((27, 27), 27)
    expected = eq.solve_equilibrium(case.model, case.problem)
    assert expected.success, expected.message
    aq = unit.aqueous[0, 1]
    org = unit.organic[0, 1]
    hydrogen = aq.flow[D1[5]]
    direct_h = expected.amounts[0] * expected.phase_mole_fractions(0)[5]
    assert p.value(hydrogen) == pytest.approx(direct_h, rel=1e-6, abs=0)
    block = adapter.stages[0, 1].equilibrium
    key = ("phase_comp_amount", (AQ, D1[5]))
    row = block.output_constraints[key]
    assert (
        iscale.get_scaling_factor(row) == iscale.get_scaling_factor(hydrogen) == pytest.approx(1 / direct_h)
    )
    assert p.value(aq.temperature) == p.value(org.temperature) == p.value(m.fs.temperature)
    assert p.value(aq.pressure) == p.value(org.pressure) == 1e5
    print("E4 H+, direct, T, P", p.value(hydrogen), direct_h, p.value(org.temperature), p.value(org.pressure))
    audit = adapter.audit()[0, 1]
    assert audit["cold"]["status"] == "same" and audit["charge"]["status"] == "passed"
    assert audit["stability"]["status"] == "none found (not a certificate)"
    assert len(audit["conserved_outlets"]) == 5
    assert all(v["status"] == "same" for v in audit["conserved_outlets"].values())
    sodium = aq.flow[D1[2]]
    solved_sodium = p.value(sodium)
    sodium.set_value(solved_sodium * 1.01)
    check = adapter.audit()[0, 1]["conserved_outlets"][AQ, D1[2]]
    assert check["status"] == "different" and check["flow"] == p.value(sodium)
    sodium.set_value(solved_sodium)
    # Retain the number of equations but substitute the conserved sodium row for H+.
    row.set_value(sodium == block._equilibrium.row(("phase_comp_amount", (AQ, D1[2]))) * u.mol / u.s)
    iscale.set_scaling_factor(row, 1 / p.value(sodium))
    assert rank(m) == ((27, 27), 26)
    mutated = adapter.stoichiometric_submatrix.copy()
    mutated[-2] = -mutated[
        adapter.imposed.index((ORG, D1[2]))
    ]  # aqueous Na: opposite transfer sign, zero reaction coefficients
    assert np.linalg.matrix_rank(mutated) == 8


@pytest.mark.parametrize(
    ("settings", "changes", "message"),
    [
        ({AQ: {"has_energy_balance": True}}, {}, "has_energy_balance"),
        ({ORG: {"has_energy_balance": True}}, {}, "has_energy_balance"),
        ({ORG: {"has_pressure_balance": True}}, {}, "organic pressure balance"),
        ({AQ: {"has_pressure_balance": False}}, {}, "Supply pressure.*has_pressure_balance=False"),
        ({}, {"pressure": 1e5}, "Omit pressure.*has_pressure_balance=True"),
        ({AQ: {"has_feed": False}}, {}, "aqueous feed"),
        ({}, {"reaction_keys": {"HAc": D1[5], "H2O": D1[5]}}, "Repeated reaction key"),
        ({}, {"reaction_keys": {"HAc": D1[2], "H2O": D1[6]}}, "Singular"),
        ({}, {"identity_component": D1[1]}, r"1-butanol: x\[aqueous\]=.*x\[organic\]="),
    ],
)
def test_refusals(
    settings: dict[str, Any], changes: dict[str, Any], message: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Build IDAES energy rows to check that the isothermal adapter rejects them.
    monkeypatch.setattr(StreamStateData, "get_enthalpy_flow_terms", lambda self, phase: 0 * u.W)
    case, m = contactor(1, settings)
    with pytest.raises(ValueError, match=message):
        attach(case, m, **changes)


def test_organic_only_product_without_transfers() -> None:
    # Structural check on protonation of acetate with molecular acid confined to organic.
    # The equilibrium target is unused in this stoichiometric test.
    supports = {AQ: (D1[3], D1[5]), ORG: (D1[4],)}
    rxn = eq.Reaction({D1[3]: -1, D1[5]: -1, D1[4]: 1}, equilibrium_constant=1, name="protonation")
    problem = eq.Problem(
        T=T,
        P=1e5,
        feed=eq.Amounts({D1[3]: 1, D1[5]: 1}),
        phases=[eq.Phase(s, kind="liquid", support=js) for s, js in supports.items()],
        reactions=[rxn],
    )
    m = p.ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    phases = {AQ: "Aq", ORG: "Org"}
    streams = {}
    for s, js in supports.items():
        package = StreamParameters(phase=phases[s], components=js)
        m.fs.add_component(s + "_params", package)
        streams[s] = {
            "property_package": package,
            "has_energy_balance": False,
            "has_pressure_balance": s == AQ,
        }
    generated = mscontactor_reactions(problem, phases=phases)
    m.fs.unit = MSContactor(number_of_finite_elements=1, streams=streams, heterogeneous_reactions=generated)
    assert not len(m.fs.unit.stream_component_interactions)
    assert generated.reaction_stoichiometry == {
        ("protonation", "Aq", D1[3]): -1,
        ("protonation", "Aq", D1[5]): -1,
        ("protonation", "Org", D1[4]): 1,
    }
    pairs, matrix = _imposed_rows(m.fs.unit, generated, (AQ, ORG), phases, {})
    assert pairs == [(ORG, D1[4])]
    np.testing.assert_array_equal(matrix, [[1]])


def prommis_extraction(*, high_loading: bool = False, partial_ions: bool = False) -> tuple[Case, Any]:
    case = reacting()
    supports = {AQ: (D1[0], D1[2], D1[3], D1[5], D1[6]), ORG: (D1[1], D1[4])}
    if partial_ions:
        supports[ORG] += (D1[2], D1[3])
    phases = {AQ: "Aq", ORG: "Org"}
    case.feed[D1[4]] = 5.0 if high_loading else 0.01
    if high_loading:
        case.feed[D1[2]] = case.feed[D1[3]] = 0.001
    assert not isinstance(case.problem.phases, eq.Discover)
    declared = []
    for phase in case.problem.phases:
        js = supports[phase.name]
        original = phase.composition_guess
        assert isinstance(original, tuple)
        guess = [original[D1.index(j)] for j in js]
        total = sum(guess)
        declared.append(replace(phase, support=js, composition_guess=[x / total for x in guess]))
    case.problem = replace(case.problem, phases=declared, feed=eq.Amounts(case.feed))
    case.options = case.options | {"temperature": T, "reaction_keys": {"HAc": D1[4], "H2O": D1[6]}}
    m = p.ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.aqueous_params = StreamParameters(phase=phases[AQ], components=supports[AQ])
    m.fs.organic_params = StreamParameters(phase=phases[ORG], components=supports[ORG])
    m.fs.extraction = SolventExtraction(
        number_of_finite_elements=1,
        aqueous_stream={"property_package": m.fs.aqueous_params},
        organic_stream={"property_package": m.fs.organic_params},
        heterogeneous_reaction_package=mscontactor_reactions(case.problem, phases=phases),
    )
    unit = m.fs.extraction.mscontactor
    for s, js in supports.items():
        inlet = getattr(unit, s + "_inlet_state")[0]
        outlet = getattr(unit, s)[0, 1]
        for j in js:
            rate = case.feed[j] / 2 if partial_ions and j in (D1[2], D1[3]) else case.feed[j]
            inlet.flow[j].fix(rate)
            outlet.flow[j].set_value(rate)
    return case, m


@pytest.mark.parametrize("explicit", [False, True])
def test_settling_requires_identified_liquids(explicit: bool) -> None:
    names = ("raffinate", "solvent")
    case, m = contactor(1, names=names)
    assert not isinstance(case.problem.phases, eq.Discover)
    mapping = dict(zip(names, ("heavy", "light"), strict=True))
    phases = [replace(ph, name=name) for ph, name in zip(case.problem.phases, mapping.values(), strict=True)]
    case.problem = replace(case.problem, phases=phases)
    labels = {"aqueous": names[0], "organic": names[1]} if explicit else {}
    adapter = attach(case, m, engine_phases=mapping, **labels)
    if explicit:
        assert p.value(adapter.stages[0, 1].settled_oa) > 0
        adapter.require_light_organic()
    else:
        with pytest.raises(ValueError, match="aqueous=.*organic="):
            adapter.require_light_organic()


def test_settling_failure_preserves_stage_audits() -> None:
    case, m = contactor(2)
    adapter = attach(case, m)
    m.fs.unit.aqueous[0, 1].flow[D1[5]].set_value(-1e-12)
    reports = adapter.audit()
    assert len(reports) == 2
    for report in reports.values():
        assert {"charge", "cold", "stability", "conserved_outlets"} <= report.keys()
    failed = reports[0, 1]["settling"]
    assert failed["status"] == "failed" and "invalid_input" in failed["message"]
    with pytest.raises(ValueError, match=r"Settling failed at stage .*1.*invalid_input"):
        adapter.require_light_organic()


def test_molar_settling_without_ionic_mass() -> None:
    case, m = contactor(1)
    retained = case.model.parameters._source
    assert retained is not None
    source: Any = deepcopy(retained[0])
    sodium = next(c for c in source["components"] if c["component_id"] == D1[2])
    del sodium["fixed"]["molar_mass"]
    case.model = Mixture(Parameters.from_mapping(source, components=D1))
    assert case.model.parameters.molar_masses[2] == 0
    adapter = attach(case, m)
    stage = adapter.stages[0, 1]
    assert stage.component("mass_density") is None
    assert p.value(stage.settled_oa) > 0
    assert adapter.audit()[0, 1]["settling"]["status"] == "unavailable"
    with pytest.raises(ValueError, match="sodium-cation.*molar_masses="):
        adapter.require_light_organic()


def test_partial_ion_settling_constraint() -> None:
    case, m = prommis_extraction(partial_ions=True)
    adapter = adapt_mscontactor(
        m.fs.extraction, model=case.model, problem=case.problem, pressure=1e5, **case.options
    )
    stage = adapter.stages[0, 1]
    unit = m.fs.extraction.mscontactor
    unit.organic_inlet_state[0].flow[D1[1]].unfix()
    m.target = p.Constraint(expr=stage.settled_oa == p.value(stage.settled_oa))
    assert np.isfinite(iscale.get_jacobian(m)[0].data).all()
    direct = eq.solve_equilibrium(case.model, case.problem)
    assert direct.success, direct.message
    assert p.value(stage.molar_density[ORG]) == pytest.approx(direct.molar_densities[1], rel=1e-10)


def test_partial_ion_settling_preserves_fitted_parameters() -> None:
    case, m = prommis_extraction(partial_ions=True)
    doc: Any = deepcopy(document_mapping(case.model.parameters))
    butanol = next(c for c in doc["components"] if c["component_id"] == D1[1])
    sigma = next(k for k in butanol["coefficients"] if k["family"] == "segment_diameter")
    sigma["value"]["magnitude"] *= 1.02
    altered = Parameters.from_mapping(doc, components=D1)
    fitted = reg.fitted_parameters(case.model.parameters, SimpleNamespace(parameters=altered._native))  # type: ignore[arg-type]
    fitted_model = Mixture(fitted)
    adapter = adapt_mscontactor(
        m.fs.extraction, model=fitted_model, problem=case.problem, pressure=1e5, **case.options
    )
    stage = adapter.stages[0, 1]
    direct_prefit = eq.solve_equilibrium(case.model, case.problem)
    direct_fitted = eq.solve_equilibrium(fitted_model, case.problem)
    assert direct_prefit.success and direct_fitted.success
    assert abs(direct_fitted.molar_densities[1] / direct_prefit.molar_densities[1] - 1.0) > 1e-2
    assert p.value(stage.molar_density[ORG]) == pytest.approx(direct_fitted.molar_densities[1], rel=1e-10)
    assert p.value(stage.molar_density[AQ]) == pytest.approx(direct_fitted.molar_densities[0], rel=1e-10)


def test_settled_flows_and_swelling() -> None:
    case, m = contactor(1)
    unit = m.fs.unit
    unit.organic_inlet_state[0].temperature.fix(T)
    unit.organic_inlet_state[0].pressure.fix(1e5)
    adapter = attach(case, m, streams=(ORG, AQ))
    solve(m)
    stage = adapter.stages[0, 1]
    direct = eq.solve_equilibrium(case.model, case.problem)
    assert direct.success, direct.message
    request = eq.SolvedStateActionRequest(
        [eq.SolvedStateObservable(eq.SolvedStateObservableKind.PhaseVolume, i) for i in range(2)],
        [eq.SolvedStateActionDirection(0.0, 0.0, [0.0] * len(D1), [])],
    )
    volumes = eq.solved_state_actions(eq.compile_problem(case.model, case.problem), direct, request).results
    assert volumes[0].value is not None and volumes[1].value is not None
    inlet_q = {}
    for i, (s, flow) in enumerate(((AQ, stage.Q_a), (ORG, stage.Q_o))):
        inlet = getattr(unit, s + "_inlet_state")[0]
        rates = np.array([p.value(inlet.flow[j]) for j in D1])
        inlet_state = case.model.state(T, P=1e5, x=list(rates / rates.sum()), phase="liquid")
        inlet_q[s] = rates.sum() / inlet_state.molar_density
        mw = np.dot(case.model.parameters.molar_masses, direct.phase_mole_fractions(i))
        assert p.value(u.convert(stage.molar_density[s], u.mol / u.m**3)) == pytest.approx(
            direct.molar_densities[i], rel=1e-10
        )
        assert p.value(u.convert(stage.mass_density[s], u.kg / u.m**3)) == pytest.approx(
            mw * direct.molar_densities[i], rel=1e-10
        )
        assert p.value(u.convert(flow, u.m**3 / u.s)) == pytest.approx(volumes[i].value, rel=1e-10, abs=0)
    assert p.value(stage.settled_oa) == pytest.approx(volumes[1].value / volumes[0].value, rel=1e-10)
    assert p.value(stage.Q_o) > inlet_q[ORG]
    assert p.value(stage.settled_oa) > inlet_q[ORG] / inlet_q[AQ]
    assert adapter.audit()[0, 1]["settling"]["status"] == "passed"
    adapter.require_light_organic()


def test_high_acid_loading_inverts_settled_densities() -> None:
    case, m = prommis_extraction(high_loading=True)
    adapter = adapt_mscontactor(
        m.fs.extraction, model=case.model, problem=case.problem, pressure=1e5, **case.options
    )
    solve(m)
    report = adapter.audit()[0, 1]["settling"]
    assert report["status"] == "inverted"
    assert report["rho_o_kg_m3"] > report["rho_a_kg_m3"]
    with pytest.raises(ValueError, match=r"Density inversion at stage .*rho_o=.* kg/m³ >= rho_a=.* kg/m³"):
        adapter.require_light_organic()


@pytest.mark.parametrize("with_state", [False, True])
def test_prommis_solvent_extraction(with_state: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    if not with_state:
        build = StreamStateData.build

        def build_flow_only(state: StreamStateData) -> None:
            build(state)
            state.del_component("temperature")
            state.del_component("pressure")

        monkeypatch.setattr(StreamStateData, "build", build_flow_only)
        monkeypatch.setattr(StreamStateData, "define_state_vars", lambda self: {"flow": self.flow})

    case, m = prommis_extraction()
    extraction = m.fs.extraction
    unit = extraction.mscontactor
    pressure = 1.2e5
    assert pressure != case.problem.P
    pressure_spec: Any = pressure
    if not with_state:
        m.fs.pressure = p.Var(m.fs.time, unit.elements, initialize=1.2, units=u.bar)
        m.fs.pressure_specification = p.Constraint(expr=m.fs.pressure[0, 1] == 1.2 * u.bar)
        pressure_spec = m.fs.pressure
    assert not unit.config.streams[AQ].has_pressure_balance
    assert not unit.config.streams[ORG].has_pressure_balance
    assert not unit.stream_component_interactions
    assert not extraction._get_performance_contents()["exprs"]

    stages = adapt_mscontactor(
        extraction, model=case.model, problem=case.problem, pressure=pressure_spec, **case.options
    )
    assert_units_consistent(m)
    assert degrees_of_freedom(m) == 0
    stage = stages.stages[0, 1]
    for name in ("temperature_specification", "equal_temperature", "pressure_specification", "equal_pressure"):
        assert hasattr(stage, name) == with_state
    solver = get_solver("ipopt", solver_options={"tol": 1e-12, "constr_viol_tol": 1e-12})
    result = solver.solve(m)
    assert result.solver.termination_condition == p.TerminationCondition.optimal, result.solver

    baseline = eq.solve_equilibrium(case.model, case.problem)
    assert baseline.success, baseline.message
    replay_problem = eq.Problem(
        T=case.problem.T,
        P=pressure,
        feed=case.problem.feed,
        row_tolerance=case.problem.row_tolerance,
        reactions=case.problem.reactions,
        neutral_reference=case.problem.neutral_reference,
        phases=case.problem.phases,
    )
    expected = eq.solve_equilibrium(case.model, replay_problem)
    assert expected.success, expected.message
    max_baseline_shift = 0.0
    for i, s in enumerate((AQ, ORG)):
        state = getattr(unit, s)[0, 1]
        if with_state:
            assert p.value(state.temperature) == pytest.approx(T)
            assert p.value(state.pressure) == pytest.approx(pressure)
        else:
            assert not hasattr(state, "temperature") and not hasattr(state, "pressure")
        x = dict(zip(D1, expected.phase_mole_fractions(i), strict=True))
        x_base = dict(zip(D1, baseline.phase_mole_fractions(i), strict=True))
        for j in state.component_list:
            expected_flow = expected.amounts[i] * x[j]
            baseline_flow = baseline.amounts[i] * x_base[j]
            assert p.value(state.flow[j]) == pytest.approx(expected_flow, rel=1e-6, abs=0)
            if expected_flow:
                max_baseline_shift = max(max_baseline_shift, abs(expected_flow - baseline_flow) / expected_flow)
    assert max_baseline_shift > 1e-5
    audit = stages.audit()[0, 1]
    assert audit["cold"]["status"] == "same" and audit["charge"]["status"] == "passed"
    assert len(audit["conserved_outlets"]) == 5
    assert all(row["status"] == "same" for row in audit["conserved_outlets"].values())


def test_active_distribution_constraint() -> None:
    case, m = prommis_extraction()
    extraction = m.fs.extraction
    unit = extraction.mscontactor
    extraction.del_component(extraction.distribution_extent_constraint)
    extraction.distribution_extent_constraint = p.Constraint(
        m.fs.time,
        unit.elements,
        rule=lambda b, t, e: unit.organic[t, e].flow[D1[4]] == unit.aqueous[t, e].flow[D1[3]],
    )
    with pytest.raises(ValueError, match="ePC-SAFT equilibrium replaces fixed distribution coefficients"):
        adapt_mscontactor(extraction, model=case.model, problem=case.problem, pressure=1e5, **case.options)


def test_side_feed_and_generated_package() -> None:
    case, m = contactor(1, {AQ: {"side_streams": [1], "has_pressure_change": True}}, predeclare=True)
    unit = m.fs.unit
    side = unit.aqueous_side_stream_state[0, 1]
    for j in D1:
        side.flow[j].fix(0.1 * case.feed[j])
    unit.aqueous_inlet_state[0].pressure.fix(101000)
    unit.aqueous_deltaP.fix(-1000)
    side.pressure.set_value(100000)
    side.temperature.fix(T)
    adapter = attach(case, m, warm_start=True, derivatives="first_order")
    solve(m)
    assert p.value(unit.organic[0, 1].pressure) == 100000
    direct = eq.solve_equilibrium(
        case.model,
        replace(case.problem, P=100000, feed=eq.Amounts({j: 1.1 * n for j, n in case.feed.items()})),
    )
    assert direct.success, direct.message
    assert p.value(unit.organic[0, 1].flow[D1[2]]) == pytest.approx(
        direct.amounts[1] * direct.phase_mole_fractions(1)[2], rel=1e-6, abs=0
    )
    audit = adapter.stages[0, 1].equilibrium.last_audit
    assert all(check["status"] == "same" for check in audit["conserved_outlets"].values())


def stage_replay(case: Case, unit: Any) -> np.ndarray:
    largest = np.zeros((2, len(D1)))
    for e in unit.elements:
        aq = unit.aqueous_inlet_state[0] if e == 1 else unit.aqueous[0, e - 1]
        org = unit.organic_inlet_state[0] if e == unit.elements.last() else unit.organic[0, e + 1]
        feed = {j: p.value(aq.flow[j] + org.flow[j]) for j in D1}
        direct = eq.solve_equilibrium(case.model, replace(case.problem, feed=eq.Amounts(feed)))
        assert direct.success, direct.message
        for i, s in enumerate((AQ, ORG)):
            state = getattr(unit, s)[0, e]
            expected = direct.amounts[i] * np.array(direct.phase_mole_fractions(i))
            actual = np.array([p.value(state.flow[j]) for j in D1])
            largest[i] = np.maximum(largest[i], np.abs(actual / expected - 1))
    return largest


@pytest.mark.parametrize("scale", [1.0, 0.1])
def test_e5_contactor(scale: float) -> None:
    case, m = contactor(5, scale=scale)
    attach(case, m)
    unit = m.fs.unit
    assert degrees_of_freedom(m) == 0
    solve(m)
    assert rank(m) == ((135, 135), 135)
    errors = stage_replay(case, unit)
    assert errors.max() <= 1e-6
    out = np.array(
        [[p.value(state.flow[j]) for j in D1] for state in (unit.aqueous[0, 5], unit.organic[0, 1])]
    )
    inlet = np.array([scale * case.feed[j] for j in D1])
    # Five left-null-space inventories of acetic-acid and water dissociation.
    inventories = np.array(
        [
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 1, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0, 1],
            [0, 0, 0, 0, 1, 1, -1],
        ]
    )
    incoming = inventories @ inlet
    scale = np.where(incoming != 0, incoming, abs(inventories) @ (inlet + out.sum(axis=0)))
    closure = np.max(abs(inventories @ (out.sum(axis=0) - inlet)) / scale)
    z = np.array(case.model.parameters.charge_numbers)
    phases = np.array(
        [[p.value(state.flow[j]) for j in D1] for s in (AQ, ORG) for state in getattr(unit, s).values()]
    )
    charge = np.max(abs(phases @ z) / (phases @ abs(z)))
    print(
        "E5 maximum relative error, aqueous H+, organic Na+, inventory, charge",
        errors.max(),
        errors[0, 5],
        errors[1, 2],
        closure,
        charge,
    )
    assert closure <= 1e-10 and charge <= 1e-10


def test_e5_twelve_lifetimes() -> None:
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve())], check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout[-2500:] + result.stderr[-2500:]


if __name__ == "__main__":
    for _ in range(12):
        case, model = contactor(5)
        attach(case, model)
        solve(model)
        previous = weakref.ref(model)
        del case, model
        gc.collect()
        assert previous() is None
