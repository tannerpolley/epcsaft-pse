"""Precipitation and dissolution on a 1 kg water basis."""

from dataclasses import replace
from typing import Any

import pyomo.environ as p  # type: ignore[import-untyped]
import pytest
from epcsaft import equilibrium as eq
from equilibrium_cases import CL, NA, WATER, Case, K, salts

from epcsaft_pse import SolidOnsetBlock, get_coupled_cyipopt_solver, solve_onset
from epcsaft_pse.equilibrium import CANDIDATE_ATOL_PER_FEED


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
    with pytest.raises(NotImplementedError, match="native P12 ASL phase-margin export"):
        build(case, fluid_phases=("vapor",))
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
