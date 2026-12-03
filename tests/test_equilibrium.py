"""Native equilibrium-ASL integration on E1–E4."""

from dataclasses import replace
from typing import Any

import numpy as np
import pyomo.environ as p  # type: ignore[import-untyped]
import pytest
from epcsaft import equilibrium as eq
from equilibrium_cases import CL, D1, NA, WATER, Case, K, T, liquids, reacting, salts
from idaes.core.util import scaling as iscale  # type: ignore[import-untyped]
from pyomo.contrib.pynumero.interfaces.pyomo_nlp import PyomoNLP  # type: ignore[import-untyped]
from pyomo.util.check_units import assert_units_consistent  # type: ignore[import-untyped]

from epcsaft_pse import EpcsaftBlock, get_coupled_cyipopt_solver

u = p.units
PHASE = "phase_comp_amount"
SOLID = "solid_amount"
H = ("system_enthalpy", None)


def block(case: Case, m: Any = None, **changes: Any) -> Any:
    if m is None:
        m = p.ConcreteModel()
    cfg = case.options | changes
    assert not isinstance(case.problem.phases, eq.Discover)
    outputs: dict[Any, Any] = {
        (PHASE, (phase.name, k)): None for phase in case.problem.phases for k in case.feed
    }
    outputs.update({(SOLID, solid.name): None for solid in case.problem.solids})
    if "isobutanol" in case.feed:
        m.heat = p.Var(units=u.kJ)
        outputs[H] = m.heat
    m.b = EpcsaftBlock(
        model=case.model,
        mode="equilibrium",
        problem=case.problem,
        state=cfg.pop("state", {"temperature": T, "pressure": case.problem.P}),
        composition=cfg.pop("composition", case.feed),
        basis="mol",
        outputs=cfg.pop("outputs", outputs),
        **cfg,
    )
    m.b.initialize()
    return m


def direct_rows(case: Case, m: Any) -> None:
    direct = eq.solve_equilibrium(case.model, case.problem)
    assert direct.success, direct.message
    assert not isinstance(case.problem.phases, eq.Discover)
    for i, phase in enumerate(case.problem.phases):
        for k, x in zip(case.model.component_ids, direct.phase_mole_fractions(i), strict=True):
            assert p.value(m.b.outputs[PHASE, (phase.name, k)]) == pytest.approx(
                x * direct.amounts[i], rel=1e-10, abs=0
            )
    for name, n in zip((s.name for s in case.problem.solids), direct.solid_amounts, strict=True):
        assert p.value(m.b.outputs[SOLID, name]) == pytest.approx(n, rel=1e-10, abs=0)


def test_e1_amounts_enthalpy_refusal_and_recovery() -> None:
    case = liquids()
    m = block(case)
    direct_rows(case, m)
    direct = eq.solve_equilibrium(case.model, case.problem)
    result = eq.derivative(case.model, direct, "SystemEnthalpy", "temperature_k")
    assert result.value is not None
    assert p.value(m.heat) == pytest.approx(result.value / 1000, rel=1e-10, abs=0)
    assert_units_consistent(m)
    # Same bound expression and native record at merged and admitted k_ij.
    row = m.b.phase_comp_amount
    record = m.b._equilibrium.args[-1]
    with pytest.raises(RuntimeError, match="phase_boundary_not_differentiable.*phase_disappeared"):
        row.evaluate([T, 1e5, 0.7, 0.3, -0.0371, record, "0", "0"])
    assert p.value(m.b.outputs[PHASE, ("organic", WATER)]) == p.value(
        m.b._expressions[PHASE, ("organic", WATER)]
    )


def test_e2_sodium_and_charge() -> None:
    case = salts(False)
    m = p.ConcreteModel()
    m.flow = p.Var(case.feed, initialize=case.feed, units=u.mol)
    b = block(case, m, composition=m.flow).b
    direct_rows(case, m)
    assert m.flow[NA].lb == 1e-20
    assert p.value(b.outputs[SOLID, "halite"] + b.outputs[PHASE, ("brine", NA)]) == pytest.approx(
        10, abs=1e-13, rel=0
    )
    m.flow[CL].set_value(10.01)
    with pytest.raises(ValueError, match="Charge imbalance"):
        b.initialize()
    m.flow[NA].set_value(-1, skip_validation=True)
    with pytest.raises(ValueError, match="Negative eliminated weight"):
        b.initialize()


def test_e3_invariant() -> None:
    case = salts(True)
    m = block(case)
    direct_rows(case, m)
    liquid = {k: p.value(m.b.outputs[PHASE, ("brine", k)]) for k in case.feed}
    halite, sylvite = (p.value(m.b.outputs[SOLID, s]) for s in ("halite", "sylvite"))
    for k, solid in ((WATER, 0), (NA, halite), (K, sylvite), (CL, halite + sylvite)):
        assert liquid[k] + solid == pytest.approx(case.feed[k], rel=1e-10, abs=0)
    assert (halite, sylvite) == pytest.approx((2.3736, 2.1441), abs=5e-5, rel=0)
    molalities = np.array([liquid[ion] for ion in (NA, K)]) / (
        liquid[WATER] * case.model.parameters.molar_masses[0]
    )
    lovera = molalities / [5.105, 2.183] - 1
    phreeqc = molalities / [5.1065, 2.0902] - 1
    print(
        "E3 molalities, solids, relative deviations (Lovera, PHREEQC)",
        molalities,
        (halite, sylvite),
        lovera,
        phreeqc,
    )
    print("Lovera 10% screen, NaCl and KCl", (np.abs(lovera) <= 0.10).tolist())


@pytest.mark.parametrize("order", ["exact", "first_order"])
def test_e3_inverse_sylvite(order: str) -> None:
    case = salts(True)
    m = p.ConcreteModel()
    m.kcl = p.Var(initialize=4, bounds=(2, 6), units=u.mol)
    m.b = EpcsaftBlock(
        model=case.model,
        mode="equilibrium",
        problem=case.problem,
        state={"temperature": T, "pressure": case.problem.P},
        derivatives=order,
        basis="mol",
        composition=case.feed | {K: m.kcl, CL: m.kcl + 8 * u.mol},
        outputs={(SOLID, "sylvite"): None},
        **case.options,
    )
    m.b.initialize()
    assert m.b.solid_amount._function == "epcsaft_equilibrium_solid_amount" + (
        "_first_order" if order == "first_order" else ""
    )
    m.b.outputs[SOLID, "sylvite"].fix(1)
    solver = get_coupled_cyipopt_solver(m)
    assert p.check_optimal_termination(solver.solve(m))
    invariant = eq.solve_equilibrium(case.model, case.problem)
    assert invariant.success, invariant.message
    # At two-solid coexistence only the solid inventory changes with the added KCl.
    assert p.value(m.kcl) == pytest.approx(case.feed[K] - invariant.solid_amounts[1] + 1, rel=1e-10)
    feed = case.feed | {K: p.value(m.kcl), CL: 8 + p.value(m.kcl)}
    r = eq.solve_equilibrium(case.model, replace(case.problem, feed=eq.Amounts(feed)))
    assert r.success, r.message
    assert r.solid_amounts[1] == pytest.approx(1, rel=1e-10)
    print("E3 KCl feed", p.value(m.kcl))


def test_e4_inventories_and_audit() -> None:
    case = reacting()
    m = block(case, warm_start=True)
    direct_rows(case, m)
    rows = np.array(
        [[p.value(m.b.outputs[PHASE, (phase, k)]) for k in D1] for phase in ("aqueous", "organic")]
    )
    organic = rows[1] / sum(rows[1])
    assert organic[2] == pytest.approx(5.270184253091113e-4, rel=1e-6)
    w, b, na, ac, acid, h, oh = rows.sum(axis=0)
    np.testing.assert_allclose(
        [na, ac + acid, b, w + oh, h + acid - oh],
        [case.feed[NA], case.feed[D1[3]], case.feed[D1[1]], case.feed[WATER], 0],
        atol=1e-12,
        rtol=0,
    )
    charges = np.array(case.model.parameters.charge_numbers)
    assert np.all(abs(rows @ charges) <= 1e-12 * (rows @ abs(charges)))
    audit = m.b.audit()
    print("E4 x(Na+), audit", organic[2], audit)
    assert audit["cold"]["status"] == "same"
    assert audit["stability"]["status"] == "none found (not a certificate)"
    assert audit["charge"]["status"] == "passed"
    var = m.b.outputs[PHASE, ("aqueous", "hydrogen-cation")]
    fixed = p.value(var) * 1.001
    var.fix(fixed)
    assert m.b.audit()["cold"]["status"] == "different"
    assert var.fixed and p.value(var) == fixed


@pytest.mark.parametrize("label", ["E1", "E2", "E3", "E4"])
def test_feed_jacobian_and_hessian(label: str) -> None:
    # Independent positive process controls on the same native feed: total throughput
    # at fixed recipe, and dilution at fixed solute inventory. Check each observable's
    # complete Hessian by assigning unit dual to that row alone.
    case = {
        "E1": liquids,
        "E2": lambda: salts(False),
        "E3": lambda: salts(True),
        "E4": reacting,
    }[label]()
    m = p.ConcreteModel()
    m.log_rate = p.Var(initialize=0.0)
    m.log_dilution = p.Var(initialize=0.0)
    coords = [m.log_rate, m.log_dilution]
    recipe = dict(case.feed)
    if label in ("E3", "E4"):
        # The independently dosed aqueous stock carries half of the solvent and
        # all KCl (E3) or sodium acetate (E4). This spans all positive feed totals.
        m.log_stock = p.Var(initialize=0.0)
        coords.append(m.log_stock)
        stock = p.exp(m.log_stock)
        recipe[WATER] *= (1 + stock) / 2
        solute = K if label == "E3" else NA
        recipe[solute] *= stock
        ion = case.options["counter_ion"]
        recipe[ion] += case.feed[solute] * (stock - 1)
    feed = {
        k: n * p.exp(m.log_rate + (m.log_dilution if k == WATER else 0)) if case.feed[k] else 0.0
        for k, n in recipe.items()
    }
    block(case, m, composition=feed)
    check_derivatives(label, m, coords, [1e-4] * len(coords))


@pytest.mark.parametrize("label", ["E1", "E2", "E3"])
def test_state_jacobian_and_hessian(label: str) -> None:
    # E4's pK records admit only 298.15 K. E1-E3 allow independent changes
    # of T and P. Use a phase split or solid amount that depends on both.
    case = {"E1": liquids, "E2": lambda: salts(False), "E3": lambda: salts(True)}[label]()
    m = p.ConcreteModel()
    m.T = p.Var(initialize=T, units=u.K)
    assert isinstance(case.problem.P, (int, float))
    m.P = p.Var(initialize=case.problem.P / 1e5, units=u.bar)
    m.log_water = p.Var(initialize=0)
    opts: dict[str, Any] = {}
    if label != "E1":
        # Water appears only in the liquid: its balance fixes it independently of T/P.
        opts["outputs"] = {(PHASE, ("brine", k)): None for k in case.feed if k != WATER}
        opts["outputs"].update({(SOLID, s.name): None for s in case.problem.solids})
    block(
        case,
        m,
        state={"temperature": m.T, "pressure": m.P},
        composition=case.feed | {WATER: case.feed[WATER] * p.exp(m.log_water)},
        **opts,
    )
    check_derivatives(label + "-TP", m, [m.T, m.P, m.log_water], [0.01, 0.01, 1e-4])


def check_derivatives(label: str, m: Any, coords: list[Any], steps: list[float]) -> None:
    for var in m.b.outputs.values():
        var.set_value(0)  # isolate the callback value from the linear output term in the FD
    m.obj = p.Objective(expr=0.0)
    nlp = PyomoNLP(m)
    cols = nlp.get_primal_indices(coords)
    center = nlp.get_primals().copy()
    analytic = nlp.evaluate_jacobian().toarray()
    hessians = []
    for duals in np.eye(nlp.n_constraints()):
        nlp.set_duals(duals)
        hessians.append(nlp.evaluate_hessian_lag().toarray())
    hess = np.array(hessians)
    # Every other column is the independent output Var in a linear constraint.
    for key, var in m.b.outputs.items():
        j = nlp.get_primal_indices([var])[0]
        r = nlp.get_constraint_indices([m.b.output_constraints[key]])[0]
        assert analytic[r, j] == 1 and np.count_nonzero(analytic[:, j]) == 1
        assert np.all(hess[:, :, j] == 0) and np.all(hess[:, j, :] == 0)
    max_fraction = [0.0, 0.0]
    max_relative = [0.0, 0.0]
    for j, h in zip(cols, steps, strict=True):
        step = np.eye(len(center))[j] * h
        samples = []
        for point in (center + step, center - step):
            nlp.set_primals(point)
            samples.append((nlp.evaluate_constraints(), nlp.evaluate_jacobian().toarray()[:, cols]))
        (fp, gp), (fm, gm) = samples
        for i, (a, plus, minus, tau) in enumerate(
            ((analytic[:, j], fp, fm, 1e-6), (hess[:, cols, j], gp, gm, 1e-5))
        ):
            error = abs((plus - minus) / (2 * h) - a)
            limit = tau * abs(a) + 10 * np.finfo(float).eps * (abs(plus) + abs(minus)) / (2 * h)
            assert np.all(error <= limit), (
                label,
                j,
                i,
                np.unravel_index(np.argmax(error / limit), a.shape),
                (error / limit).max(),
            )
            max_fraction[i] = max(max_fraction[i], float(np.max(error / limit)))
            max_relative[i] = max(max_relative[i], float(np.max(error / abs(a))))
    print(
        label,
        "maximum Jacobian/Hessian error as fraction of Engine criterion",
        max_fraction,
        "relative",
        max_relative,
    )


def test_e4_coupled_warm_start_audits_returned_split() -> None:
    case = reacting()
    target = eq.solve_equilibrium(case.model, case.problem)
    assert target.success, target.message
    m = p.ConcreteModel()
    sodium = case.feed[NA]
    m.salt = p.Var(initialize=sodium * 1.01, bounds=(0.5 * sodium, 2 * sodium), units=u.mol)
    key = (PHASE, ("organic", NA))
    block(
        case,
        m,
        composition=case.feed | {NA: m.salt, D1[3]: m.salt},
        outputs={key: None},
        warm_start=True,
    )
    expected = target.amounts[1] * target.phase_mole_fractions(1)[2]
    m.b.outputs[key].fix(expected)
    result = get_coupled_cyipopt_solver(m, tol=1e-12, constr_viol_tol=1e-12).solve(m)
    assert p.check_optimal_termination(result)
    assert p.value(m.salt) == pytest.approx(sodium, rel=1e-8)
    assert m.b.last_audit["cold"]["status"] == "same"
    assert m.b.last_audit["stability"]["status"] == "none found (not a certificate)"


def test_custom_dosing_and_scaling() -> None:
    case = liquids()
    m = p.ConcreteModel()
    m.dose = p.Var(initialize=20.0, units=u.mmol)
    m.organic_water = p.Var(units=u.mmol)
    key = (PHASE, ("organic", WATER))
    iscale.set_scaling_factor(m.organic_water, 0.02)
    block(
        case,
        m,
        composition=None,
        feed_controls=(m.dose,),
        feed_offset=(0.68, 0.3),
        feed_matrix=((0.001,), (0.0,)),
        outputs={key: m.organic_water, H: None},
    )
    row = m.b.output_constraints[H]
    iscale.set_scaling_factor(row, 1e-3)
    heat = m.b.outputs[H]
    old_scale = iscale.get_scaling_factor(heat)
    m.dose.set_value(40.0)
    m.b.update_scaling()
    m.b.initialize()
    assert iscale.get_scaling_factor(m.organic_water) == 0.02
    assert iscale.get_scaling_factor(row) == 1e-3
    assert iscale.get_scaling_factor(heat) == pytest.approx(1 / abs(p.value(heat)))
    assert iscale.get_scaling_factor(heat) != old_scale
    target = replace(case.problem, feed=eq.Amounts({WATER: 0.72, "isobutanol": 0.3}))
    direct = eq.solve_equilibrium(case.model, target)
    assert direct.success, direct.message
    assert p.value(m.organic_water) == pytest.approx(
        1000 * direct.amounts[0] * direct.mole_fractions[0], rel=1e-10
    )
    assert m.b.audit()["cold"]["status"] == "same"
    assert_units_consistent(m)


def test_mapped_salt_audit_retains_outputs_outside_solid_domain() -> None:
    case = salts(False)
    m = p.ConcreteModel()
    m.T = p.Var(initialize=T, units=u.K)
    m.molality = p.Var(["Na_+", "Cl_-"], initialize=10, units=u.mol / u.kg)
    key = (PHASE, ("brine", "Na_+"))
    m.b = EpcsaftBlock(
        model=case.model,
        mode="equilibrium",
        problem=case.problem,
        state={"temperature": m.T, "pressure": 101325},
        composition=m.molality,
        species={"H2O": WATER, "Na_+": NA, "Cl_-": CL},
        counter_ion="Cl_-",
        outputs={key: None, (SOLID, "halite"): None},
    )
    m.b.initialize()
    direct = eq.solve_equilibrium(case.model, case.problem)
    assert direct.success, direct.message
    val = p.value(m.b.outputs[key])
    assert val == pytest.approx(direct.amounts[0] * direct.mole_fractions[1], rel=1e-10, abs=0)
    m.T.set_value(310)  # Clarke–Glew v1 ends at 308.15 K.
    audit = m.b.audit()
    assert audit["cold"]["status"] == "failed" and "temperature" in audit["cold"]["message"]
    assert audit["stability"]["status"] == "refused" and "outside" in audit["stability"]["message"]
    assert p.value(m.b.outputs[key]) == val
