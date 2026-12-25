"""Solid and neutral fluid onset against native equilibrium flashes."""

from dataclasses import replace
from math import log
from typing import Any

import pyomo.environ as p  # type: ignore[import-untyped]
import pytest
from epcsaft import equilibrium as eq
from equilibrium_cases import CL, NA, WATER, Case, K, T, liquids, salts
from pyomo.contrib.pynumero.exceptions import PyNumeroEvaluationError  # type: ignore[import-untyped]

from epcsaft_pse import (
    EpcsaftBlock,
    FluidOnsetPhase,
    SolidOnsetBlock,
    get_coupled_cyipopt_solver,
    onset,
    solve_onset,
)
from epcsaft_pse.equilibrium import CANDIDATE_ATOL_PER_FEED, SATURATION_THRESHOLD


@pytest.fixture(scope="module")
def case() -> Case:
    return salts(True)


def build(case: Case, dose: float | None = None, **kwargs: Any) -> Any:
    m = p.ConcreteModel()
    m.kcl = p.Var(initialize=dose or 1)
    if dose is None:
        m.kcl.fix()
        m.nacl = p.Param(initialize=1.0, mutable=True)
    else:
        m.nacl = p.Expression(expr=2 * m.kcl)
    m.b = SolidOnsetBlock(
        model=case.model,
        state={"temperature": 298.15, "pressure": 101325},
        feed={WATER: case.feed[WATER], NA: m.nacl, K: m.kcl, CL: m.nacl + m.kcl},
        solids=case.problem.solids,
        neutral_reference=case.problem.neutral_reference,
        counter_ion=CL,
        **kwargs,
    )
    return m


def native(case: Case, na: float, k: float) -> Any:
    feed = {WATER: case.feed[WATER], NA: na, K: k, CL: na + k}
    result = eq.solve_equilibrium(case.model, replace(case.problem, feed=eq.Amounts(feed)))
    assert result.success, result.message
    return result.solid_amounts


@pytest.mark.parametrize("method", ["exact", "fischer_burmeister"])
def test_crossing(case: Case, method: str) -> None:
    m = build(case)
    path = [(1, 1), (8, 1), (8, 4), (1, 8)]
    error = phantom = 0.0
    for na, k in path + path[-2::-1]:
        m.nacl.set_value(na)
        m.kcl.fix(k)
        result = solve_onset(m, method=method)
        assert result.converged and result.regular, result
        expected = [10.0**-k for k in range(2, 19, 2)]
        if method == "exact":
            expected.append(0.0)
        assert [tau for tau, _ in result.history] == expected
        assert m.b.property.audit()["endpoint"]["status"] == "passed"
        assert [x.solid for x in result.solids] == ["halite", "sylvite"]
        for x, ref, scale in zip(result.solids, native(case, na, k), (na, k), strict=True):
            assert x.branch == ("present" if scale > 1 else "absent")
            assert x.bias == min(x.amount / scale, -x.saturation_index)
            error = max(error, abs(x.amount - ref))
            if x.branch == "absent":
                phantom = max(phantom, abs(x.amount))
                assert abs(x.amount) <= CANDIDATE_ATOL_PER_FEED * (case.feed[WATER] + 2 * (na + k))
            if method == "exact":
                assert x.amount == pytest.approx(ref, rel=1e-10, abs=0)
                assert x.amount >= 0 and x.saturation_index <= 0
                assert (x.amount if x.branch == "absent" else x.saturation_index) == 0
            else:
                assert abs(x.amount - ref) <= 1e-8 * scale
    print(method, "max error", error, "phantom", phantom)


def test_halite_kink(case: Case) -> None:
    m = build(case)
    onset = 8 - native(case, 8, 1)[0]
    amounts = {}
    for delta in (-0.01, -1e-4, -1e-7, 0.0, 1e-7, 1e-4, 0.01):
        m.nacl.set_value(onset + delta)
        result = solve_onset(m)
        assert result.converged, result
        x = result.solids[0]
        amounts[delta] = x.amount

        if abs(delta) <= 1e-7:
            assert result.regular is False
        if delta == 0:
            assert x.branch == "onset"
        if abs(delta) >= 1e-4:
            assert result.regular is True
    # Both sides of the smoothed kink differ from the fixed-branch slopes.
    assert 0 < (amounts[0] - amounts[-1e-7]) / 1e-7 < 1
    assert 0 < (amounts[1e-7] - amounts[0]) / 1e-7 < 1
    slope = (amounts[1e-7] - amounts[-1e-7]) / 2e-7
    print("kink slope", slope)
    assert 0 < slope < 1
    for sign, expected in ((-1, 0), (1, 1)):
        side = (amounts[sign * 0.01] - amounts[sign * 1e-4]) / (sign * 0.0099)
        assert side == pytest.approx(expected, abs=1e-8)
    for delta, branch in ((3e-8, "onset"), (1e-7, "present")):
        m.nacl.set_value(onset + delta)
        result = solve_onset(m, method="exact")
        x = result.solids[0]
        print("exact", delta, x, result.regular)
        assert result.converged, result
        assert x.amount == pytest.approx(delta, abs=1e-11)
        assert x.saturation_index == 0 and x.branch == branch
        assert result.regular is (branch == "present")


def test_product(case: Case) -> None:
    m = build(case)
    m.b.initialize()
    m.b.tau.set_value(1e-6)
    solver = get_coupled_cyipopt_solver(m, tol=1e-12, constr_viol_tol=1e-12)
    assert p.check_optimal_termination(solver.solve(m))
    for s in m.b.solid_amount:
        assert m.b.scaled_amount[s]() * m.b.stability_gap[s]() == pytest.approx(1e-6, abs=1e-11)


@pytest.mark.parametrize("guess", [2.0, 4.0, 6.0])
def test_embedded(case: Case, guess: float) -> None:
    m = build(case, guess)
    m.target = p.Constraint(expr=m.b.solid_amount["sylvite"] == 2)
    result = solve_onset(m)
    print("embedded", guess, m.kcl(), m.b.solid_amount["halite"]())
    assert result.converged, result
    assert m.b.amount_scale["sylvite"]() == guess
    assert m.kcl() == pytest.approx(3.85585973044, rel=1e-10)
    assert m.b.solid_amount["halite"]() == pytest.approx(2.08529118857, rel=1e-10)


def test_refusals(case: Case) -> None:
    m = build(case)
    with pytest.raises(ValueError, match="method"):
        solve_onset(m, method="other")
    m.kcl.unfix()
    with pytest.raises(ValueError, match="DOF"):
        solve_onset(m)
    m.kcl.fix()
    for var in (m.b.solid_amount["halite"], m.b.saturation_index["halite"]):
        var.fix(0)
        with pytest.raises(ValueError, match="separate equality constraint"):
            solve_onset(m)
        var.unfix()
    for bad in (0, -1):
        m.kcl.fix(bad)
        with pytest.raises(ValueError, match=K):
            solve_onset(m)
    m.kcl.fix(1)
    assert solve_onset(m, method="exact").converged
    m.obj = p.Objective(expr=m.b.liquid_amount[NA])
    with pytest.raises(ValueError, match="objective"):
        solve_onset(m)
    assert m.b.complementarity.active
    assert all(not v.fixed for v in m.b.solid_amount.values())
    m.obj.deactivate()
    result = solve_onset(m, max_iter=0)
    assert not result.converged and result.history[0][1] == "maxIterations"


ALCOHOL = "isobutanol"
BUBBLE = FluidOnsetPhase("gas", "vapor", {WATER: 0.5, ALCOHOL: 0.5})
DEW = FluidOnsetPhase("condensate", "liquid", {WATER: 0.2, ALCOHOL: 0.8})
LLE = FluidOnsetPhase("aqueous", "liquid", {WATER: 0.99, ALCOHOL: 0.01})
STEAM = FluidOnsetPhase("steam", "vapor", {WATER: 1.0})
METHODS = ["exact", "fischer_burmeister"]
# Native organic binodal and local absolute margin slope (mol^-1), issue #53.
Z0 = 0.4559431176752144
SLOPE = 0.606755789742517


def floor_refusal() -> None:
    with pytest.raises(NotImplementedError) as error:
        build(salts(True), fluid_phases=(STEAM,))
    assert str(error.value) == (
        "Fluid onset requires native P12 ASL phase-margin export (tannerpolley/epcsaft#476)"
    )


def test_missing_serializer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(onset, "phase_margin_serializer", lambda: None)
    floor_refusal()


def neutral(c: Case, *trials: FluidOnsetPhase, z: float = 0.2, pressure: float = 1e5,
            parent: str = "liquid") -> Any:
    m = p.ConcreteModel()
    m.z = p.Var(initialize=z)
    m.z.fix()
    m.P = p.Var(initialize=pressure)
    m.P.fix()
    m.b = SolidOnsetBlock(
        model=c.model, state={"temperature": T, "pressure": m.P}, phase=parent,
        feed={WATER: m.z, ALCOHOL: 1 - m.z}, fluid_phases=trials,
    )
    return m


def budget(n: float, total: float = 1.0) -> float:
    return 1e-8 * abs(n) + CANDIDATE_ATOL_PER_FEED * total


def check_neutral(c: Case, m: Any, result: Any, branch: str, method: str,
                  near: bool = False) -> float:
    assert result.converged, result
    f = result.fluids[0]
    assert f.branch == branch
    trial = m.b.config.fluid_phases[0]
    assert (f.phase, f.kind) == (trial.name, trial.kind)
    z = m.z()
    feed = {WATER: z, ALCOHOL: 1 - z}
    phases = [eq.Phase("parent", kind=m.b.config.phase, support=tuple(feed), composition_guess=feed)]
    if branch == "present":
        phases.append(eq.Phase(trial.name, kind=trial.kind, support=tuple(feed),
                               composition_guess=trial.composition))
    problem = replace(c.problem, P=m.P(), phases=phases, feed=eq.Amounts(feed))
    ref = eq.solve_equilibrium(c.model, problem)
    assert ref.success, ref.message
    if branch == "present":
        # Resolve phase identity independently of the flash's phase ordering.
        x = [f.composition[i] for i in feed]
        rho = c.model.state(T, P=m.P(), x=x, phase=f.kind).molar_density
        distances = [
            sum((x[j] - ref.mole_fractions[2*i+j])**2 for j in range(2))
            + log(ref.molar_densities[i] / rho)**2 for i in range(2)
        ]
        assert distances[1] < distances[0]
        amount = ref.amounts[1]
    else:
        report = eq.stability_test(eq.compile_problem(c.model, problem), ref)
        assert report.no_descent_in_trial_set and not report.unresolved_reasons, report.message
        amount = 0.0
    if branch == "no_trial":
        assert f.amount == 0 and f.margin is None and f.composition is None
        assert f.phase in result.message and "returned_to_parent" in result.message
    else:
        assert min(f.scaled_amount, f.margin) >= -SATURATION_THRESHOLD
        assert max(f.margin_residual, f.fraction_residual) <= SATURATION_THRESHOLD
        zero = f.amount if branch == "absent" else f.margin
        assert abs(zero) <= (0 if method == "exact" else SATURATION_THRESHOLD)
    assert abs(f.amount - amount) <= budget(amount) + (f.margin_residual / SLOPE if near else 0)
    return amount


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("trial,parent,path", [
    (BUBBLE, "liquid", (3100, 2700, 2300)),
    (DEW, "vapor", (1600, 1900, 2300)),
    (LLE, "liquid", (0.4, 0.5, 0.6)),
])
def test_fluid_path(method: str, trial: FluidOnsetPhase, parent: str, path: tuple[float, ...]) -> None:
    if onset.phase_margin_serializer() is None:
        return floor_refusal()
    c = liquids()
    m = neutral(c, trial, parent=parent)
    for point in path + path[-2::-1]:
        (m.z if trial == LLE else m.P).fix(point)
        result = solve_onset(m, method=method)
        check_neutral(c, m, result, "absent" if point == path[0] else "present", method)


@pytest.mark.parametrize("method", METHODS)
def test_binodal(method: str) -> None:
    if onset.phase_margin_serializer() is None:
        return floor_refusal()
    c = liquids()
    m = neutral(c, LLE, z=Z0)
    schedule = [10.0**-k for k in range(2, 19, 2)]
    if method == "exact":
        schedule.append(0.0)
        kink = solve_onset(m, method=method)
        assert kink.converged and not kink.regular and kink.fluids[0].branch == "onset", kink
    step = 1e-5
    for sign, branch in [(-1, "absent"), (1, "present")]:
        actual, expected = [], []
        for j in ([1, 2] if method == "exact" else [1]):
            m.z.fix(Z0 + sign * j * step)
            result = solve_onset(m, method=method)
            assert [tau for tau, _ in result.history] == schedule
            assert result.history[-1][1] == "optimal"
            expected.append(check_neutral(c, m, result, branch, method, near=True))
            actual.append(result.fluids[0].amount)
        if method == "exact":
            slope = (actual[1] - actual[0]) / (sign * step)
            native_slope = (expected[1] - expected[0]) / (sign * step)
            assert abs(slope - native_slope) <= sum(map(budget, expected)) / step
            if sign < 0:
                assert slope == 0


def test_return_to_parent() -> None:
    if onset.phase_margin_serializer() is None:
        return floor_refusal()
    c = liquids()
    m = neutral(c, LLE)
    for z in [0.2, 0.5, 0.2]:
        m.z.fix(z)
        check_neutral(c, m, solve_onset(m, method="exact"), "present" if z == 0.5 else "no_trial", "exact")


def brine(c: Case, na: float, pressure: float, *, solids: bool = True,
          trial: FluidOnsetPhase = STEAM, parent: str = "liquid") -> Any:
    m = p.ConcreteModel()
    m.P = p.Var(initialize=pressure)
    m.P.fix()
    k = 0.5 if K in c.feed else 0.0
    feed = {**c.feed, NA: na, CL: na+k}
    if k:
        feed[K] = k
    m.b = SolidOnsetBlock(
        model=c.model, state={"temperature": T, "pressure": m.P}, phase=parent, feed=feed,
        solids=c.problem.solids if solids else (), fluid_phases=(trial,),
        neutral_reference=c.problem.neutral_reference, counter_ion=CL,
    )
    return m


def test_brine_margin() -> None:
    if onset.phase_margin_serializer() is None:
        return floor_refusal()
    c = salts(False)
    pressure = 3046.245791304  # 1.005 times the native bubble pressure, Pa
    m = brine(c, c.feed[WATER] / 48, pressure, solids=False)
    result = solve_onset(m, method="exact")
    assert result.converged, result
    f = result.fluids[0]
    assert f.branch == "absent" and f.amount == 0 and f.margin is not None
    vapor = c.model.state(T, P=pressure, x=[1, 0, 0], phase="vapor")
    liquid = c.model.state(T, P=pressure, x=[0.96, 0.02, 0.02], phase="liquid")
    v, l = vapor.log_fugacity_coefficient, liquid.log_fugacity_coefficient
    assert v and l and v[0] is not None and l[0] is not None
    expected = v[0] - log(0.96) - l[0]
    assert abs(f.margin - expected) <= 1e-12


def observe_refusals(m: Any, monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, float]]:
    """Distinguish a fresh native refusal at the split from a stale hold-out message."""
    refusals: list[tuple[str, float]] = []
    evaluate = m.b.margin_callback.evaluate_fgh

    def observe(*args: Any, **kwargs: Any) -> Any:
        try:
            return evaluate(*args, **kwargs)
        except RuntimeError as error:
            refusals.append((str(error), m.b.liquid_amount[WATER]()))
            raise

    monkeypatch.setattr(m.b.margin_callback, "evaluate_fgh", observe)
    return refusals


@pytest.mark.parametrize("na,pressure,halite,vapor,release", [
    (1, 1e5, False, False, False),
    (8, 1e5, True, False, False),
    (5, 2500, False, True, False),
    (8, 2300, True, True, False),
    (5, 2300, True, True, True),
])
def test_salt_flash(
    na: float, pressure: float, halite: bool, vapor: bool, release: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    if onset.phase_margin_serializer() is None:
        return floor_refusal()
    ternary = halite and vapor
    c = salts(ternary)
    m = brine(c, na, 1e6 if release else pressure)
    if release:
        m.P.unfix()
        m.target = p.Constraint(expr=m.P == pressure)
        refusals = observe_refusals(m, monkeypatch)
    result = solve_onset(m, method="exact")
    assert result.converged, result
    if release:
        assert "trial_branch_mismatch" in refusals[0][0]
        assert len(result.history) == 20
    feed = m.b.config.feed
    assert not isinstance(c.problem.phases, eq.Discover)
    phases = list(c.problem.phases)
    if vapor:
        phases.append(eq.Phase("steam", kind="vapor", support=(WATER,), composition_guess=(1.0,)))
    problem = replace(c.problem, phases=phases, feed=eq.Amounts(feed), P=pressure)
    ref = eq.solve_equilibrium(c.model, problem)
    assert ref.success, ref.message
    total = sum(feed.values())
    assert result.balance_residual <= CANDIDATE_ATOL_PER_FEED * total
    for state, n in zip(result.solids, ref.solid_amounts, strict=True):
        assert state.branch == ("present" if halite and state.solid == "halite" else "absent")
        assert abs(state.amount - n) <= budget(n, total)
    f = result.fluids[0]
    assert f.branch == ("present" if vapor else "absent")
    n_vapor = ref.amounts[1] if vapor else 0.0
    assert abs(f.amount - n_vapor) <= budget(n_vapor, total)


def test_saturated_brine_pressure() -> None:
    if onset.phase_margin_serializer() is None:
        return floor_refusal()
    c = salts(False)
    m = brine(c, 8, 2500)
    m.P.unfix()
    m.target = p.Constraint(expr=m.b.fluid_amount["steam"] == c.feed[WATER] / 2)
    result = solve_onset(m, method="exact")
    assert result.converged, result
    f = result.fluids[0]
    assert result.solids[0].branch == f.branch == "present"
    assert f.margin_residual is not None
    # Native bubble solve on the halite-equilibrated liquid, Pa and Pa^-1.
    reference = 2368.730866648148
    assert abs(m.P() - reference) <= 1e-10 * reference + f.margin_residual / 0.000421281608669


@pytest.mark.parametrize("start", [1900, 2700, 3100])
def test_free_pressure(start: float) -> None:
    if onset.phase_margin_serializer() is None:
        return floor_refusal()
    c = liquids()
    m = neutral(c, BUBBLE, pressure=start)
    m.P.unfix()
    target = 0.2842568248280911  # native vapor amount at 2300 Pa
    m.target = p.Constraint(expr=m.b.fluid_amount["gas"] == target)
    result = solve_onset(m, method="exact")
    check_neutral(c, m, result, "present", "exact")
    assert abs(result.fluids[0].amount - target) <= budget(target)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("pressure", [1e5, 1e6])
def test_embedded_release(method: str, pressure: float, monkeypatch: pytest.MonkeyPatch) -> None:
    if onset.phase_margin_serializer() is None:
        return floor_refusal()
    c = liquids()
    trials = (LLE, BUBBLE) if pressure == 1e6 else (LLE,)
    m = neutral(c, *trials, pressure=pressure)
    m.z.unfix()
    m.target = p.Constraint(expr=m.z == 0.5)
    refusals = observe_refusals(m, monkeypatch)
    result = solve_onset(m, method=method)
    assert any("returned_to_parent" in msg and water == 0.2 for msg, water in refusals)
    check_neutral(c, m, result, "present", method)
    assert len(result.history) == (20 if method == "exact" else 18)
    if pressure == 1e6:
        water_at_mismatch = [w for msg, w in refusals if "trial_branch_mismatch" in msg]
        assert 0.2 in water_at_mismatch and m.b.liquid_amount[WATER]() in water_at_mismatch
        gas = result.fluids[1]
        assert gas.branch == "no_trial" and gas.amount == 0
        assert gas.phase in result.message and "trial_branch_mismatch" in result.message


def test_fluid_refusals() -> None:
    if onset.phase_margin_serializer() is None:
        return floor_refusal()
    c = liquids()
    with pytest.raises(ValueError, match="at least one"):
        neutral(c)
    with pytest.raises(ValueError, match="names must be unique"):
        neutral(c, BUBBLE, replace(LLE, name=BUBBLE.name))
    with pytest.raises(ValueError, match="per kind"):
        neutral(c, LLE, DEW)
    with pytest.raises(ValueError, match=ALCOHOL):
        neutral(c, STEAM)
    neutral(c, replace(STEAM, omit=(ALCOHOL,)))
    salt = salts(False)
    for bad in [replace(STEAM, composition={WATER: 1, NA: 1}), replace(STEAM, omit=(NA,))]:
        with pytest.raises(ValueError, match=NA):
            brine(salt, 1, 1e5, trial=bad)
    for solids in (True, False):
        with pytest.raises(ValueError, match="vapor parent"):
            brine(salt, 1, 1e5, solids=solids, parent="vapor")
    m = neutral(c, BUBBLE, pressure=2300)
    for var in [m.b.fluid_amount["gas"], m.b.phase_margin["gas"], m.b.trial_fraction["gas", WATER]]:
        var.fix(0)
        with pytest.raises(ValueError, match="separate equality constraint"):
            solve_onset(m)
        var.unfix()
    m.other = EpcsaftBlock(
        model=c.model, state={"temperature": T, "pressure": m.P},
        composition=m.b.liquid_amount, basis="amount", outputs={}, derivatives="first_order",
    )
    with pytest.raises(ValueError, match="Mixed EpcsaftBlock derivatives"):
        solve_onset(m)


def test_held_coupling() -> None:
    if onset.phase_margin_serializer() is None:
        return floor_refusal()
    m = neutral(liquids(), LLE)
    m.z.unfix()
    m.target = p.Constraint(expr=m.b.fluid_amount["aqueous"] == 0.1)
    result = solve_onset(m)
    assert not result.converged and not result.history and result.fluids[0].branch == "unresolved"
    assert "returned_to_parent" in result.message


def test_evaluation_error(monkeypatch: pytest.MonkeyPatch) -> None:
    if onset.phase_margin_serializer() is None:
        return floor_refusal()
    m = neutral(liquids(), BUBBLE, pressure=2300)

    def fail(*args: Any, **kwargs: Any) -> None:
        raise PyNumeroEvaluationError("other property")

    monkeypatch.setattr(type(get_coupled_cyipopt_solver(m)), "solve", fail)
    with pytest.raises(PyNumeroEvaluationError, match="other property"):
        solve_onset(m)


def test_absence_triggers(monkeypatch: pytest.MonkeyPatch) -> None:
    if onset.phase_margin_serializer() is None:
        return floor_refusal()
    m = neutral(liquids(), BUBBLE, pressure=1e6)
    result = solve_onset(m)
    f = result.fluids[0]
    assert result.converged and f.branch == "no_trial" and f.amount == 0
    assert f.phase in result.message and "trial_branch_mismatch" in result.message
    message = ("epcsaft_phase_margin:trial_density_unavailable:0:trial: "
               "no stable density root (count 0), check the units (K, Pa)")

    def unavailable(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError(message)

    monkeypatch.setattr(m.b.margin_callback, "evaluate_fgh", unavailable)
    result = solve_onset(m)
    assert not result.converged and not result.regular and not result.history
    assert result.fluids[0].branch == "unresolved" and message in result.message
