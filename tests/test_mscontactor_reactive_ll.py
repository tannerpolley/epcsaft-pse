"""S4c-2. Reactive extraction on a common completed enthalpy basis."""

from dataclasses import replace
from math import fsum
from typing import Any

import epcsaft as engine
import numpy as np
import pyomo.environ as p  # type: ignore[import-untyped]
import pytest
from epcsaft import equilibrium as eq
from idaes.core import FlowDirection, FlowsheetBlock, MaterialFlowBasis  # type: ignore[import-untyped]
from idaes.core.util.model_statistics import degrees_of_freedom  # type: ignore[import-untyped]
from idaes.models.unit_models import MSContactor  # type: ignore[import-untyped]
from pyomo.util.check_units import assert_units_consistent  # type: ignore[import-untyped]
from test_mscontactor_flows import FluidStreamParameters, _solve_coupled

from epcsaft_pse import adapt_mscontactor
from epcsaft_pse._capabilities import supports_phase_enthalpy
from epcsaft_pse.examples.reactive_ll import (
    ACETATE,
    ACID,
    FEED,
    SPECIES,
    WATER,
    P,
    reactive_ll,
)

STREAMS = ("aq", "org")
AQ = {j: n * f for (j, n), f in zip(FEED.items(), (0.95, 0.01, 0.005, 0, 0, 0), strict=True)}
ORG = {j: n - AQ[j] for j, n in FEED.items()}
SIDE = {j: 0.1 * n for j, n in AQ.items()}


def _build(count: int = 1, *, mass: bool = False, inlet_t: float = 303.15) -> Any:
    model, problem = reactive_ll()
    m = p.ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    basis = MaterialFlowBasis.mass if mass else MaterialFlowBasis.molar
    streams = {}
    for s in STREAMS:
        props = FluidStreamParameters(phase=s.title(), components=SPECIES, flow_basis=basis)
        m.fs.add_component(s + "_params", props)
        streams[s] = {
            "property_package": props, "has_energy_balance": False, "has_pressure_balance": s == "aq",
            "flow_direction": FlowDirection.forward if s == "aq" else FlowDirection.backward,
            "side_streams": [2] if count == 3 and s == "aq" else None,
        }
    m.fs.unit = unit = MSContactor(number_of_finite_elements=count, streams=streams)
    mw = dict(zip(SPECIES, model.parameters.molar_masses, strict=True))
    scale = mw if mass else dict.fromkeys(SPECIES, 1.0)
    for s, feed, t in (("aq", AQ, inlet_t), ("org", ORG, 313.15)):
        inlet = getattr(unit, s + "_inlet_state")[0]
        inlet.temperature.fix(t)
        inlet.pressure.fix(P)
        for j, n in feed.items():
            inlet.flow[j].fix(n * scale[j])
            for state in getattr(unit, s).values():
                state.flow[j].set_value(n * scale[j])
    if count == 3:
        side = unit.aq_side_stream_state[0, 2]
        side.temperature.fix(303.15)
        for j, n in SIDE.items():
            side.flow[j].fix(n * scale[j])
    adapt_mscontactor(
        unit, model=model, problem=problem, temperature=308.15, counter_ion=ACETATE,
        identity_component=WATER, minimum_gap=0.1, energy=True,
    )
    return m


def _native(model: engine.Mixture, problem: eq.Problem) -> tuple[Any, float, np.ndarray]:
    state = eq.solve_equilibrium(model, problem)
    assert state.success and min(state.amounts) > 0, state.message
    h = state.system_property(eq.compile_problem(model, problem), eq.SolvedStateObservableKind.SystemEnthalpy)
    assert h.value is not None, h.diagnostic_message
    n = np.array([n * np.array(state.phase_mole_fractions(i)) for i, n in enumerate(state.amounts)])
    return state, h.value, n


def _inlet(problem: eq.Problem, i: int, t: float, feed: dict[str, float]) -> eq.Problem:
    assert not isinstance(problem.phases, eq.Discover)
    return replace(problem, T=t, phases=[problem.phases[i]], feed=eq.Amounts(feed))


@pytest.mark.parametrize("sodium", [False, True])
def test_thermal_completion_requires_only_charge_freedom(sodium: bool) -> None:
    from epcsaft_pse.examples._salt_inputs import NA
    from epcsaft_pse.examples.reactive_ll import _parameters, neutral_calorics

    _, q = reactive_ll()
    ids = (*SPECIES, NA) if sodium else SPECIES
    neutral = neutral_calorics()
    if sodium:
        assert not isinstance(q.phases, eq.Discover)
        phases = [
            replace(ph, support=ids, composition_guess=[*ph.composition_guess, 1e-5])  # type: ignore[misc]
            for ph in q.phases
        ]
        ref = eq.NeutralReference(solvent=WATER, standard_molality_mol_per_kg=1,
                                  solute_molality_ratios=dict(zip(ids[1:], (1, 1, 2, 1, 2, 1), strict=True)))
        q = replace(q, phases=phases, neutral_reference=ref, feed=eq.Amounts(FEED | {NA: 1e-5, ACETATE: 1e-5}))
    else:
        neutral[2] = []
    record = engine.ThermochemistryRecord(P, [*neutral, *[[] for _ in ids[3:]]])
    model = engine.Mixture(_parameters(ids), thermochemistry=record)
    state = eq.solve_equilibrium(model, q)
    assert state.success, state.message
    h = state.system_property(eq.compile_problem(model, q), eq.SolvedStateObservableKind.SystemEnthalpy)
    assert h.status == eq.SolvedStateActionStatus.ReferenceUnavailable
    assert "freedom exceeds full charge gauge" in str(h.diagnostic_message)


def _closure(m: Any, model: engine.Mixture, problem: eq.Problem) -> None:
    unit = m.fs.unit
    last = unit.elements.last()
    mw = np.array(model.parameters.molar_masses) if unit.flow_basis == MaterialFlowBasis.mass else 1
    # W + H3O+ + OH-, butanol and HAc + Ac- span the charge-neutral conserved space.
    def inventory(n: np.ndarray) -> np.ndarray:
        return np.array([n[0] + n[3] + n[4], n[1], n[2] + n[5]])

    def outlet(s: str, e: int) -> tuple[np.ndarray, float]:
        n = np.array([getattr(unit, s)[0, e].flow[j].value for j in SPECIES]) / mw
        assert abs(n[3] - n[4] - n[5]) <= 1e-12 * sum(n)
        return n, unit.equilibrium_stages[0, e].phase_enthalpy[s].value

    boundary = []
    for i, feed, t in ((0, AQ, 303.15), (1, ORG, 313.15), (0, SIDE, 303.15)):
        if feed is SIDE and last == 1:
            continue
        _, h, _ = _native(model, _inlet(problem, i, t, feed))
        boundary.append((np.array(list(feed.values())), h))

    def check(label: Any, inputs: list[Any], outputs: list[Any], duty: float) -> None:
        a, b = (inventory(sum(n for n, _ in streams)) for streams in (inputs, outputs))
        material = max(abs(a - b) / np.maximum(a, b))
        energy = fsum([*(h for _, h in inputs), duty, *(-h for _, h in outputs)])
        scale = max(sum(abs(h) for _, h in inputs) + abs(duty), sum(abs(h) for _, h in outputs))
        print(label, "mol/s", a - b, "W", energy, "relative", material, abs(energy) / scale)
        assert material <= 1e-12 and abs(energy) <= 1e-12 * scale

    for e in unit.elements:
        stage = unit.equilibrium_stages[0, e]
        ins = [boundary[0] if e == 1 else outlet("aq", e - 1), boundary[1] if e == last else outlet("org", e + 1)]
        if e == 2:
            ins.append(boundary[2])
        outs = [outlet(s, e) for s in STREAMS]
        check(e, ins, outs, stage.heat_duty.value)
        audit = stage.equilibrium.audit()
        print("phase sum W", audit["enthalpy"]["phase_sum_error_W"], audit["stability"]["status"])
        assert audit["enthalpy"]["status"] == "same" and audit["cold"]["status"] == "same", audit
        assert all(c["status"] == "same" for c in audit["conserved_outlets"].values())
    check("overall", boundary, [outlet("aq", last), outlet("org", 1)], sum(g.heat_duty.value for g in unit.equilibrium_stages.values()))


def _mixed_actions(model: engine.Mixture, q: eq.Problem, phases: list[Any], t: float) -> None:
    # One charge-neutral path in T, P, water and acid. ASL packs the upper triangle by column.
    d = np.array([1, 1000, 0.001, 0, 0.001, 0, 0])
    exact = np.array([
        [np.dot(d, g[:7]), fsum(
            (1 if i == j else 2) * d[i] * d[j] * h[j * (j + 1) // 2 + i]
            for j in range(7) for i in range(j + 1)
        )] for _, g, h in phases
    ])

    def branch(step: float) -> np.ndarray:
        feed = FEED | {WATER: FEED[WATER] + step * d[2], ACID: FEED[ACID] + step * d[4]}
        state = eq.solve_equilibrium(model, replace(q, T=t + step, P=P + step * d[1], feed=eq.Amounts(feed)))
        assert state.success and min(state.amounts) > 0, state.message
        assert state.phase_mole_fractions(0)[0] - state.phase_mole_fractions(1)[0] > 0.1
        return np.array([eq.derivative(model, state, ("PhaseEnthalpy", i), "temperature_k").value for i in (0, 1)])

    center = branch(0)
    differences = []
    for step in (0.4, 0.2, 0.1):
        plus, minus = branch(step), branch(-step)
        differences.append(np.column_stack(((plus - minus) / (2 * step), (plus + minus - 2 * center) / step**2)))
    coarse, medium, fine = differences
    # Centered stencils are second order. Require refinement and the observed truncation envelope.
    assert np.all(abs(fine - medium) < abs(medium - coarse))
    assert np.all(abs(fine - exact) <= abs(fine - medium) / 2)
    print("mixed first and second action error", fine - exact)


def test_adiabatic_ph_isothermal_duty_and_perturbed_outlet_actions() -> None:
    if not supports_phase_enthalpy():
        with pytest.raises(ValueError, match="needs phase_enthalpy"):
            _build()
        return
    model, q = reactive_ll()
    assert isinstance(q.T, float)
    aq, ha, na = _native(model, _inlet(q, 0, 303.15, AQ))
    _, ho, no = _native(model, _inlet(q, 1, 313.15, ORG))
    ph, hp, np_ph = _native(model, replace(q, T=eq.Free(308.15), enthalpy_j=ha + ho))
    assert abs(hp - ha - ho) <= 1e-12 * abs(hp)
    assert abs(ph.temperature - q.T) >= 0.5
    m = _build()
    unit = m.fs.unit
    stage = unit.equilibrium_stages[0, 1]
    assert_units_consistent(m)
    assert degrees_of_freedom(m) == 0
    _solve_coupled(m)
    _closure(m, model, q)
    t = unit.aq[0, 1].temperature.value
    assert abs(t - ph.temperature) < 1e-4
    for i, s in enumerate(STREAMS):
        actual = [getattr(unit, s)[0, 1].flow[j].value for j in SPECIES]
        np.testing.assert_allclose(actual, np_ph[i], rtol=1e-8, atol=1e-10)
    shift = abs(np_ph[:, 5].sum() - na[0, 5] - no[0, 5]) / FEED[ACID]
    print("PH K", t, t - ph.temperature, "PH W", hp - ha - ho, "acetate fraction shift", shift)
    assert shift >= 0.001

    # dH_p/dT_in = (dH_p/dT_out) (dH_aq,in/dT_in) / (dH_sys/dT_out).
    cp = eq.derivative(model, aq, "SystemEnthalpy", "temperature_k").action
    b = stage.equilibrium
    args = [p.value(x) for x in b._equilibrium.args[:-1]] + [b._equilibrium.record]
    total_h, grad, hess = b.system_enthalpy.evaluate_fgh(args, fgh=2)
    phases = [b.phase_enthalpy.evaluate_fgh([*args, str(i)], fgh=2) for i in range(2)]
    assert sum(row[0] for row in phases) == total_h
    for j, expected in ((1, grad), (2, hess)):
        # Real T/P and five independent feed coordinates, then string selectors.
        size = 7 if j == 1 else 28
        np.testing.assert_allclose(np.sum([x[j][:size] for x in phases], axis=0), expected[:size], rtol=1e-10, atol=1e-12)
    _mixed_actions(model, q, phases, t)
    assert cp is not None
    analytic = np.array([cp * g[0] / grad[0] for _, g, _ in phases])
    step = 0.01
    branches = []
    for dt in (-step, step):
        changed = _build(inlet_t=303.15 + dt)
        _solve_coupled(changed)
        out = changed.fs.unit.equilibrium_stages[0, 1]
        branches.append(np.array([out.phase_enthalpy[s].value for s in STREAMS]))
    fd = (branches[1] - branches[0]) / (2 * step)
    print("outlet W/K", analytic, "FD error", fd - analytic)
    np.testing.assert_allclose(fd, analytic, rtol=1e-6)

    _, ht, nt = _native(model, q)
    duty = ht - (ha + ho)
    unit.aq[0, 1].temperature.fix(q.T)
    stage.heat_duty.unfix()
    _solve_coupled(m)
    assert abs(stage.heat_duty.value - duty) <= 1e-8 * abs(duty)
    extent = nt.sum(axis=0) - na[0] - no[0]
    extra = 0.0
    for j, rx in zip((5, 4), q.reactions, strict=True):
        law = rx.correlation
        assert law is not None
        extra += extent[j] * engine.GAS_CONSTANT_J_PER_MOL_K * (-law.b + law.c * q.T)
    print("duty W", duty, stage.heat_duty.value - duty, "double count W", extra, "ratio", abs(extra / duty) * 1e8)
    assert abs(extra) >= 100 * 1e-8 * abs(duty)


@pytest.mark.parametrize("mass", [False, True])
def test_three_stage_countercurrent_side_feed(mass: bool) -> None:
    if not supports_phase_enthalpy():
        with pytest.raises(ValueError, match="needs phase_enthalpy"):
            _build(3, mass=mass)
        return
    m = _build(3, mass=mass)
    assert_units_consistent(m)
    assert degrees_of_freedom(m) == 0
    _solve_coupled(m)
    unit = m.fs.unit
    temperatures = [unit.aq[0, e].temperature.value for e in unit.elements]
    print("cascade K", temperatures)
    assert temperatures[0] < temperatures[1] < temperatures[2]
    _closure(m, *reactive_ll())
