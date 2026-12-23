"""Coupled cyipopt solver configuration, optional Reaktoro loading, and equilibrium derivative deferral."""

import os
import subprocess
import sys
from dataclasses import replace
from inspect import Parameter, signature
from pathlib import Path
from typing import Any

import epcsaft as engine
import idaes.core.util.scaling as iscale  # type: ignore[import-untyped]
import numpy as np
import pyomo.environ as p  # type: ignore[import-untyped]
import pytest
from engine_inputs import NACL, halite_declaration, packet_root
from epcsaft import equilibrium as eq
from epcsaft.idaes import asl_library
from epcsaft.pynumero import EquilibriumPyomoNLP
from equilibrium_cases import liquids, salts
from idaes.core import FlowsheetBlock  # type: ignore[import-untyped]
from pyomo.contrib.pynumero.asl import AmplInterface  # type: ignore[import-untyped]
from pyomo.contrib.pynumero.interfaces.cyipopt_interface import CyIpoptNLP  # type: ignore[import-untyped]
from pyomo.contrib.pynumero.interfaces.external_grey_box import (  # type: ignore[import-untyped]
    ExternalGreyBoxBlock,
    ExternalGreyBoxModel,
)
from pyomo.contrib.pynumero.interfaces.pyomo_grey_box_nlp import (  # type: ignore[import-untyped]
    PyomoNLPWithGreyBoxBlocks,
)
from pyomo.contrib.pynumero.interfaces.pyomo_nlp import PyomoNLP  # type: ignore[import-untyped]
from reaktoro_pse.core.util_classes.cyipopt_solver import get_cyipopt_watertap_solver  # type: ignore[import-untyped]
from reaktoro_pse.reaktoro_block import ReaktoroBlock  # type: ignore[import-untyped]
from scipy.sparse import coo_matrix  # type: ignore[import-untyped]

from epcsaft_pse import (
    ActivityReferenceError,
    ConservedEquilibriumParameterBlock,
    EnthalpyBasisError,
    EpcsaftBlock,
    get_coupled_cyipopt_solver,
)
from epcsaft_pse import _capabilities as caps

T = 298.15  # K
P = 101325.0  # Pa
SI = ("saturation_index", "halite")
PHASE = "phase_comp_amount"
u = p.units
SRC_ROOT = str(Path(__file__).resolve().parents[1] / "src")
TESTS_ROOT = str(Path(__file__).resolve().parent)


def _assert_same_engine(got: Any, want: Any) -> None:
    got_arr = np.asarray(got, dtype=float)
    want_arr = np.asarray(want, dtype=float)
    assert np.all(np.isfinite(got_arr)) and np.all(np.isfinite(want_arr))
    scale = max(float(np.max(np.abs(got_arr))), float(np.max(np.abs(want_arr))), 1.0)
    limit = max(1e-12 * scale, 1e-10 * scale)
    np.testing.assert_allclose(got_arr, want_arr, atol=limit, rtol=0.0)


def held_brine() -> engine.Mixture:
    return engine.Mixture(engine.Parameters.from_packets(packet_root(), [("held-2014-strategy2/1", NACL)]))


@pytest.fixture(scope="module")
def v2_saturation() -> float:
    # Independent native solid/liquid equilibrium of a supersaturated feed.
    mixture = held_brine()
    result = eq.solve_equilibrium(
        mixture,
        eq.Problem(
            T=T,
            P=P,
            phases=[eq.Phase("liquid", kind="liquid")],
            feed=eq.Molalities({ion: 10 for ion in NACL[1:]}, solvent=("water",), solvent_mass_kg=1),
            **halite_declaration(version=2),
        ),
    )
    assert result.success, result.message
    # One kg of water, entirely in the liquid. The sodium in that liquid is its molality.
    return result.amounts[0] * result.mole_fractions[1]


def halite_model(order: str, version: int = 2) -> Any:
    m = p.ConcreteModel()
    m.temperature = p.Var(initialize=T, units=u.K)
    m.pressure = p.Var(initialize=P, units=u.Pa)
    m.temperature.fix()
    m.pressure.fix()
    m.molality = p.Var(initialize=4, units=u.mol / u.kg)
    m.brine = EpcsaftBlock(
        model=held_brine(),
        state={"temperature": m.temperature, "pressure": m.pressure},
        composition={ion: m.molality for ion in NACL[1:]},
        counter_ion="chloride-anion",
        outputs={SI: None},
        derivatives=order,
        **halite_declaration(version),
    )
    m.brine.initialize()
    m.brine.outputs[SI].fix(0.0)
    return m


def _equilibrium_nlp_model(order: str = "exact") -> Any:
    case = liquids()
    m = p.ConcreteModel()
    m.T = p.Var(initialize=300.0, bounds=(292.0, 308.0), units=u.K)
    m.iso = p.Var(initialize=0.31, bounds=(0.24, 0.38), units=u.mol)
    org_water = (PHASE, ("organic", "water"))
    aq_iso = (PHASE, ("aqueous", "isobutanol"))
    m.b = EpcsaftBlock(
        mode="equilibrium",
        derivatives=order,
        basis="mol",
        model=case.model,
        problem=case.problem,
        state={"temperature": m.T, "pressure": 1e5},
        composition={"water": 0.7, "isobutanol": m.iso},
        outputs={org_water: None, aq_iso: None},
        **case.options,
    )
    m.b.initialize()
    w_org = m.b.outputs[org_water]
    iso_aq = m.b.outputs[aq_iso]
    m.spec = p.Constraint(expr=w_org + 2.0 * iso_aq == 0.275 * u.mol)
    m.obj = p.Objective(
        expr=((m.T / u.K - 298.15) / 5.0) ** 2 + ((m.iso / u.mol - 0.30) / 0.05) ** 2 + 0.2 * (w_org / u.mol)
    )
    return m


class Square(ExternalGreyBoxModel):
    def input_names(self) -> list[str]:
        return ["x"]

    def output_names(self) -> list[str]:
        return ["square"]

    def set_input_values(self, values: Any) -> None:
        self.x = values[0]

    def evaluate_outputs(self) -> Any:
        return np.array([self.x**2])

    def evaluate_jacobian_outputs(self) -> Any:
        return coo_matrix([[2 * self.x]])


class SquareWithHessian(Square):
    def set_output_constraint_multipliers(self, values: Any) -> None:
        self.multiplier = values[0]

    def evaluate_hessian_outputs(self) -> Any:
        return coo_matrix(([2 * self.multiplier], ([0], [0])), shape=(1, 1))


class EqualityObjectiveGreyBox(ExternalGreyBoxModel):
    def input_names(self) -> list[str]:
        return ["x", "sq"]

    def equality_constraint_names(self) -> list[str]:
        return ["sq_def"]

    def has_objective(self) -> bool:
        return True

    def set_input_values(self, values: Any) -> None:
        self.x = float(values[0])
        self.sq = float(values[1])

    def set_equality_constraint_multipliers(self, values: Any) -> None:
        self.lam = float(values[0])

    def evaluate_equality_constraints(self) -> Any:
        return np.array([self.x**2 - self.sq])

    def evaluate_jacobian_equality_constraints(self) -> Any:
        return coo_matrix(([2.0 * self.x, -1.0], ([0, 0], [0, 1])), shape=(1, 2))

    def evaluate_hessian_equality_constraints(self) -> Any:
        return coo_matrix(([2.0 * self.lam], ([0], [0])), shape=(2, 2))

    def evaluate_objective(self) -> float:
        return (self.x - 2.0) ** 2

    def evaluate_grad_objective(self) -> Any:
        return np.array([2.0 * (self.x - 2.0), 0.0])

    def evaluate_hessian_objective(self) -> Any:
        return coo_matrix(([2.0], ([0], [0])), shape=(2, 2))


def solve_saturation(m: Any, reference: float) -> float:
    solver = get_coupled_cyipopt_solver(m)
    expected_mode = "limited-memory" if m.brine.derivatives == "first_order" else "exact"
    assert solver.options.get("hessian_approximation", "exact") == expected_mode
    result = solver.solve(m)
    assert result.solver.termination_condition == p.TerminationCondition.optimal
    audit = m.brine.audit()
    assert audit["endpoint"]["status"] == audit["charge"]["status"] == "passed"
    molality = p.value(m.molality)
    assert molality == pytest.approx(reference, rel=1e-8)
    return molality


def test_halite_f3_table_34() -> None:
    m = halite_model("exact", version=1)
    solver = get_coupled_cyipopt_solver(m)
    result, nlp = solver.solve(m, return_nlp=True)
    assert type(nlp) is PyomoNLP
    assert list(m.component_objects(p.Objective, descend_into=True)) == []
    assert result.solver.termination_condition == p.TerminationCondition.optimal
    assert p.value(m.molality) == pytest.approx(6.29890460910619, rel=1e-8)


def test_halite_with_toy_grey_box(v2_saturation: float) -> None:
    roots = []
    for order, external in (("exact", SquareWithHessian()), ("first_order", Square())):
        m = halite_model(order)
        m.square = p.Var(initialize=16)
        m.grey = ExternalGreyBoxBlock()
        m.grey.set_external_model(external, inputs=[m.molality], outputs=[m.square])
        solver = get_coupled_cyipopt_solver(m)
        result, nlp = solver.solve(m, return_nlp=True)
        assert isinstance(nlp, PyomoNLPWithGreyBoxBlocks)
        assert list(m.component_objects(p.Objective, descend_into=True)) == []
        assert result.solver.termination_condition == p.TerminationCondition.optimal
        roots.append(p.value(m.molality))
        assert roots[-1] == pytest.approx(v2_saturation, rel=1e-8)
        assert p.value(m.square) == pytest.approx(v2_saturation**2, rel=1e-8)
    assert roots[0] == pytest.approx(roots[1], rel=1e-8)

    # Exact equilibrium paired with an active grey box carrying its own objective must retain
    # PyomoNLPWithGreyBoxBlocks (never dropping grey-box constraints) and leak no dummy Objective.
    case = salts(False)
    m_eq = p.ConcreteModel()
    m_eq.na = p.Var(initialize=9.5, bounds=(7.0, 12.0), units=u.mol)
    m_eq.sq = p.Var(initialize=90.0)
    m_eq.b = EpcsaftBlock(
        mode="equilibrium",
        derivatives="exact",
        basis="mol",
        model=case.model,
        problem=case.problem,
        state={"temperature": T, "pressure": P},
        composition=case.feed | {"sodium-cation": m_eq.na, "chloride-anion": m_eq.na},
        outputs={("solid_amount", "halite"): None},
        **case.options,
    )
    m_eq.b.initialize()
    target = eq.solve_equilibrium(case.model, case.problem)
    assert target.success
    m_eq.b.outputs[("solid_amount", "halite")].fix(target.solid_amounts[0])
    m_eq.grey = ExternalGreyBoxBlock()
    m_eq.grey.set_external_model(EqualityObjectiveGreyBox(), inputs=[m_eq.na, m_eq.sq])
    res_eq, nlp_eq = get_coupled_cyipopt_solver(m_eq, tol=1e-10, constr_viol_tol=1e-10).solve(m_eq, return_nlp=True)
    assert isinstance(nlp_eq, PyomoNLPWithGreyBoxBlocks)
    assert list(m_eq.component_objects(p.Objective, descend_into=True)) == []
    assert res_eq.solver.termination_condition == p.TerminationCondition.optimal
    assert p.value(m_eq.na) == pytest.approx(10.0, rel=1e-8)
    assert p.value(m_eq.sq) == pytest.approx(100.0, rel=1e-8)


def test_halite_with_reaktoro(v2_saturation: float) -> None:
    roots = []
    for order in ("exact", "first_order"):
        m = halite_model(order)
        # The Reaktoro sodium inventory supplies the ePC-SAFT molality on one kg
        # of solvent. Inverting SI = 0 must change the salt fed to Reaktoro.
        m.feed = p.Var(["H2O", "Na", "Cl"], initialize=4, units=u.mol)
        m.feed["H2O"].fix(1 / m.brine.config.model.parameters.molar_masses[0])
        m.neutral_feed = p.Constraint(expr=m.feed["Na"] == m.feed["Cl"])
        m.pH = p.Var(initialize=7)
        m.pH.fix()
        m.dissolved_na = p.Var(initialize=4, units=u.mol)
        m.reaktoro = ReaktoroBlock(
            database="PhreeqcDatabase",
            database_file="pitzer.dat",
            aqueous_phase={"composition": m.feed, "convert_to_rkt_species": True},
            system_state={"temperature": m.temperature, "pressure": m.pressure, "pH": m.pH},
            outputs={("elementAmount", "Na"): m.dissolved_na},
        )
        m.reaktoro.initialize()
        (grey,) = m.component_data_objects(ExternalGreyBoxBlock, active=True)
        assert callable(grey.get_external_model().evaluate_hessian_outputs)
        m.sodium_balance = p.Constraint(expr=m.dissolved_na == m.molality * u.kg)
        m.objective = p.Objective(expr=m.feed["Na"])
        roots.append(solve_saturation(m, v2_saturation))
        assert p.value(m.feed["Na"]) == pytest.approx(v2_saturation, rel=1e-8)
    assert roots[0] == pytest.approx(roots[1], rel=1e-8)
    assert get_coupled_cyipopt_solver(halite_model("exact"), reaktoro=True).name == "cyipopt-watertap"


def test_equilibrium_cyipopt_nlp_deferral_and_parity() -> None:
    m_ord = _equilibrium_nlp_model("exact")
    m_def = _equilibrium_nlp_model("exact")
    ordinary_nlp = PyomoNLP(m_ord)
    deferred_nlp = EquilibriumPyomoNLP(m_def)
    assert type(deferred_nlp._asl).__name__ == "_AmplInterface"

    counts = {"eval_f": 0, "eval_g": 0, "eval_deriv_f": 0, "eval_jac_g": 0, "eval_hes_lag": 0, "exact_hes": 0}
    asl = deferred_nlp._asl

    def _counted(key: str, fn: Any) -> Any:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            counts[key] += 1
            return fn(*args, **kwargs)

        return wrapper

    asl.eval_f = _counted("eval_f", asl.eval_f)
    asl.eval_g = _counted("eval_g", asl.eval_g)
    asl.eval_deriv_f = _counted("eval_deriv_f", asl.eval_deriv_f)
    asl.eval_jac_g = _counted("eval_jac_g", asl.eval_jac_g)
    asl.eval_hes_lag = _counted("eval_hes_lag", asl.eval_hes_lag)
    asl._exact.eval_hes_lag = _counted("exact_hes", asl._exact.eval_hes_lag)

    ordinary = CyIpoptNLP(ordinary_nlp)
    deferred = CyIpoptNLP(deferred_nlp)
    try:
        # Pyomo 6.10.1 CyIpoptNLP.__init__ probes Jacobian and Hessian sparsity once at init.
        assert counts["eval_jac_g"] == 1
        assert counts["eval_hes_lag"] == counts["exact_hes"] == 1
        np.testing.assert_array_equal(deferred.jacobianstructure()[0], ordinary.jacobianstructure()[0])
        np.testing.assert_array_equal(deferred.jacobianstructure()[1], ordinary.jacobianstructure()[1])
        np.testing.assert_array_equal(deferred.hessianstructure()[0], ordinary.hessianstructure()[0])
        np.testing.assert_array_equal(deferred.hessianstructure()[1], ordinary.hessianstructure()[1])

        idx_t, idx_iso = deferred_nlp.get_primal_indices([m_def.T, m_def.iso])
        x1 = deferred.x_init().copy()
        x2 = x1.copy()
        x2[idx_t] = 303.5
        x2[idx_iso] = 0.285

        hes_before = counts["eval_hes_lag"]
        for pt in (x1, x2):
            _assert_same_engine(deferred.objective(pt), ordinary.objective(pt))
            _assert_same_engine(deferred.gradient(pt), ordinary.gradient(pt))
            _assert_same_engine(deferred.constraints(pt), ordinary.constraints(pt))
            _assert_same_engine(deferred.jacobian(pt), ordinary.jacobian(pt))
        # Value, gradient, constraint and Jacobian calls must trigger zero Hessian evaluations.
        assert counts["eval_hes_lag"] == counts["exact_hes"] == hes_before

        jac_x1 = ordinary.jacobian(x1).copy()
        jac_x2 = ordinary.jacobian(x2).copy()
        assert np.max(np.abs(jac_x1 - jac_x2)) > 1e-4

        multipliers = (
            (np.array([1.5, -0.8, 2.1]), 0.6),
            (np.array([-2.0, 1.9, -0.4]), 1.7),
        )
        hessians: dict[tuple[int, int], np.ndarray] = {}
        for i, pt in enumerate((x1, x2)):
            # Move value and first-order readers first so Hessian must set the exact reader's point.
            _ = deferred.constraints(pt)
            _ = deferred.jacobian(pt)
            assert counts["eval_hes_lag"] == hes_before
            for j, (y, sigma) in enumerate(multipliers):
                h_def = deferred.hessian(pt, y, sigma).copy()
                h_ord = ordinary.hessian(pt, y, sigma).copy()
                _assert_same_engine(h_def, h_ord)
                hessians[i, j] = h_ord
                hes_before += 1
                assert counts["eval_hes_lag"] == counts["exact_hes"] == hes_before

        assert np.max(np.abs(hessians[0, 0] - hessians[1, 0])) > 1e-4
        assert np.max(np.abs(hessians[0, 0] - hessians[0, 1])) > 1e-4
    finally:
        ordinary.close()
        deferred.close()

    # Compare full solves (deferred EquilibriumPyomoNLP vs ordinary PyomoNLP) and first-order retention.
    m_solve_def = _equilibrium_nlp_model("exact")
    m_solve_def.dual = p.Suffix(direction=p.Suffix.IMPORT_EXPORT)
    res_def, used_nlp = get_coupled_cyipopt_solver(
        m_solve_def, tol=1e-12, constr_viol_tol=1e-12, dual_inf_tol=1e-10
    ).solve(m_solve_def, return_nlp=True)
    assert isinstance(used_nlp, EquilibriumPyomoNLP)
    assert res_def.solver.termination_condition == p.TerminationCondition.optimal

    m_solve_ord = _equilibrium_nlp_model("exact")
    m_solve_ord.dual = p.Suffix(direction=p.Suffix.IMPORT_EXPORT)
    raw = p.SolverFactory("cyipopt")
    for k, v in {
        "tol": 1e-12,
        "constr_viol_tol": 1e-12,
        "dual_inf_tol": 1e-10,
        "acceptable_iter": 0,
        "bound_relax_factor": 0.0,
        "nlp_scaling_method": "user-scaling",
    }.items():
        raw.config.options[k] = v
    res_ord, ord_nlp = raw.solve(m_solve_ord, return_nlp=True)
    assert type(ord_nlp) is PyomoNLP
    assert res_ord.solver.termination_condition == p.TerminationCondition.optimal

    _assert_same_engine([p.value(m_solve_def.T), p.value(m_solve_def.iso)], [p.value(m_solve_ord.T), p.value(m_solve_ord.iso)])
    _assert_same_engine(p.value(m_solve_def.obj), p.value(m_solve_ord.obj))
    _assert_same_engine(m_solve_def.dual[m_solve_def.spec], m_solve_ord.dual[m_solve_ord.spec])

    case = liquids()
    replay = eq.solve_equilibrium(
        case.model,
        replace(
            case.problem,
            T=p.value(m_solve_def.T),
            P=1e5,
            feed=eq.Amounts({"water": 0.7, "isobutanol": p.value(m_solve_def.iso)}),
        ),
    )
    assert replay.success
    _assert_same_engine(
        p.value(m_solve_def.b.outputs[PHASE, ("organic", "water")]),
        replay.amounts[0] * replay.phase_mole_fractions(0)[0],
    )

    m_first = _equilibrium_nlp_model("first_order")
    solver_first = get_coupled_cyipopt_solver(m_first, tol=1e-10, constr_viol_tol=1e-10, dual_inf_tol=1e-8)
    assert solver_first.options["hessian_approximation"] == "limited-memory"
    res_first, nlp_first = solver_first.solve(m_first, return_nlp=True)
    assert type(nlp_first) is PyomoNLP
    assert res_first.solver.termination_condition == p.TerminationCondition.optimal
    assert p.value(m_first.T) == pytest.approx(p.value(m_solve_def.T), rel=1e-7)
    assert p.value(m_first.iso) == pytest.approx(p.value(m_solve_def.iso), rel=1e-7)


def test_scaling_partial_scaling_duals_and_solution_loading() -> None:
    # Partial scaling: subblock-only variable, constraint, or objective scaling (NL and grey-box).
    for mode in ("var_only", "con_only", "obj_only", "grey_obj_only"):
        m = p.ConcreteModel()
        m.x = p.Var(initialize=2.5, bounds=(1.0, 5.0))
        m.sub = p.Block()
        m.sub.y = p.Var(initialize=1.0)
        m.sub.c = p.Constraint(expr=m.x + 2.0 * m.sub.y == 5.0)
        m.sub.o = p.Objective(expr=(m.x - 1.0) ** 2 + (m.sub.y - 1.0) ** 2)
        if mode == "var_only":
            iscale.set_scaling_factor(m.sub.y, 10.0)
        elif mode == "con_only":
            iscale.set_scaling_factor(m.sub.c, 0.2)
        else:
            iscale.set_scaling_factor(m.sub.o, 4.0)
        if mode == "grey_obj_only":
            m.sq = p.Var(initialize=6.0)
            m.grey = ExternalGreyBoxBlock()
            m.grey.set_external_model(SquareWithHessian(), inputs=[m.x], outputs=[m.sq])
        res = get_coupled_cyipopt_solver(m, tol=1e-12, constr_viol_tol=1e-12, dual_inf_tol=1e-12).solve(m)
        assert res.solver.termination_condition == p.TerminationCondition.optimal
        assert p.value(m.x) == pytest.approx(1.4, rel=1e-10)
        assert p.value(m.sub.y) == pytest.approx(1.8, rel=1e-10)

    # Full scaling on an exact equilibrium problem with an active variable bound: verify duals,
    # bound multipliers via KKT stationarity, and load_solutions=False.
    m_eq = _equilibrium_nlp_model("exact")
    m_eq.T.setlb(299.0)  # Active lower bound at the optimum (unconstrained optimum is near 298.15 K).
    m_eq.dual = p.Suffix(direction=p.Suffix.IMPORT_EXPORT)
    m_eq.ipopt_zL_out = p.Suffix(direction=p.Suffix.IMPORT)
    m_eq.ipopt_zU_out = p.Suffix(direction=p.Suffix.IMPORT)
    iscale.set_scaling_factor(m_eq.T, 1e-2)
    iscale.set_scaling_factor(m_eq.iso, 3.0)
    iscale.set_scaling_factor(m_eq.spec, 5.0)
    iscale.set_scaling_factor(m_eq.obj, 2.0)

    init_t, init_iso = p.value(m_eq.T), p.value(m_eq.iso)
    solver = get_coupled_cyipopt_solver(m_eq, tol=1e-12, constr_viol_tol=1e-12, dual_inf_tol=1e-10)
    unloaded = solver.solve(m_eq, load_solutions=False)
    assert unloaded.solver.termination_condition == p.TerminationCondition.optimal
    assert p.value(m_eq.T) == init_t and p.value(m_eq.iso) == init_iso
    assert len(unloaded.solution) == 1 and len(unloaded.solution[0].variable) > 0
    assert len(unloaded.solution[0].constraint) > 0

    loaded, nlp = solver.solve(m_eq, return_nlp=True)
    assert isinstance(nlp, EquilibriumPyomoNLP)
    assert loaded.solver.termination_condition == p.TerminationCondition.optimal
    assert p.value(m_eq.T) == pytest.approx(299.0, rel=1e-11)
    assert m_eq.ipopt_zL_out[m_eq.T] > 1e-3

    # Independent KKT stationarity check in unscaled coordinates: grad f + J^T y - z_L + z_U = 0.
    grad = nlp.evaluate_grad_objective()
    jac = nlp.evaluate_jacobian().toarray()
    y = np.array([m_eq.dual[c] for c in nlp.get_pyomo_constraints()])
    z_l = np.array([m_eq.ipopt_zL_out[v] for v in nlp.get_pyomo_variables()])
    z_u = np.array([m_eq.ipopt_zU_out[v] for v in nlp.get_pyomo_variables()])
    kkt_residual = grad + jac.T @ y - z_l + z_u
    assert float(np.max(np.abs(kkt_residual))) <= 1e-8


def test_pre_and_post_solve_guards_on_engine_only_path() -> None:
    # Pre-solve activity reference guard.
    m_act = p.ConcreteModel()
    m_act.T = p.Var(initialize=T, units=u.K)
    m_act.P = p.Var(initialize=1e5, units=u.Pa)
    m_act.T.fix()
    m_act.P.fix()
    m_act.mol = p.Var(initialize=1.0, units=u.mol / u.kg)
    m_act.b = EpcsaftBlock(
        model=held_brine(),
        state={"temperature": m_act.T, "pressure": m_act.P},
        composition={ion: m_act.mol for ion in NACL[1:]},
        counter_ion="chloride-anion",
        outputs={("ln_mean_activity_coefficient", NACL[1:]): None},
    )
    m_act.b.initialize()
    m_act.b.outputs["ln_mean_activity_coefficient", NACL[1:]].fix(-0.4)
    solver = get_coupled_cyipopt_solver(m_act)
    m_act.T.fix(305.0)
    if caps.ionic_reference_serializer() is None:
        with pytest.raises(ActivityReferenceError, match="refresh_activity_reference"):
            solver.solve(m_act)
    else:
        m_act.mol.fix()
        m_act.b.outputs["ln_mean_activity_coefficient", NACL[1:]].unfix()
        assert p.check_optimal_termination(solver.solve(m_act))
        assert p.value(m_act.b.activity_temperature) == 305.0

    # Pre-solve system-enthalpy consumer guard.
    case = liquids()
    m_enth = p.ConcreteModel()
    m_enth.fs = FlowsheetBlock(dynamic=False)
    m_enth.fs.params = ConservedEquilibriumParameterBlock(
        model=case.model,
        problem=case.problem,
        inventories={"W": {"water": 1}, "B": {"isobutanol": 1}},
        engine_controls=("W", "B"),
        feed_matrix={"water": [1.0, 0.0], "isobutanol": [0.0, 1.0]},
        phases={"organic": "Org", "aqueous": "Aq"},
        identity_component="isobutanol",
        minimum_gap=0.1,
        enthalpy="system",
    )
    m_enth.fs.st = m_enth.fs.params.build_state_block([0], has_phase_equilibrium=True, defined_state=True)
    st = m_enth.fs.st[0]
    st.temperature.fix(T)
    st.pressure.fix(1e5)
    st.flow_mol_comp["W"].fix(0.7)
    st.flow_mol_comp["B"].fix(0.3)
    m_enth.fs.st.initialize()
    m_enth.bad_q = p.Var(initialize=0.0, units=u.W)
    m_enth.bad = p.Constraint(expr=m_enth.bad_q == st.enth_flow)
    with pytest.raises(EnthalpyBasisError, match="bad consumes the system-total enth_flow"):
        get_coupled_cyipopt_solver(m_enth).solve(m_enth)


@pytest.mark.parametrize(("order", "limited"), [("exact", True), ("first_order", False)])
def test_contradictory_hessian_mode(order: str, limited: bool) -> None:
    m = halite_model(order)
    with pytest.raises(ValueError, match="limited_memory"):
        get_coupled_cyipopt_solver(m, limited_memory=limited)
    option = "limited-memory" if limited else "exact"
    with pytest.raises(ValueError, match="hessian_approximation"):
        get_coupled_cyipopt_solver(m, solver_options={"hessian_approximation": option})


def test_mixed_and_inactive_blocks() -> None:
    m = halite_model("exact")
    m.other = halite_model("first_order")
    with pytest.raises(ValueError, match="Mixed"):
        get_coupled_cyipopt_solver(m)
    m.other.deactivate()
    m.grey = ExternalGreyBoxBlock([0, 1])
    m.grey[0].set_external_model(SquareWithHessian())
    m.grey[1].set_external_model(Square())
    with pytest.raises(ValueError, match=r'grey\[1\].*derivatives="first_order"'):
        get_coupled_cyipopt_solver(m)
    m.grey[1].deactivate()
    assert get_coupled_cyipopt_solver(m).options.get("hessian_approximation", "exact") == "exact"

    # Pyomo's PyomoNLPWithGreyBoxBlocks still loads grey-box data whose own
    # active flag stays True under a deactivated parent Block.
    m.inactive_parent = p.Block()
    m.inactive_parent.stray = ExternalGreyBoxBlock()
    m.inactive_parent.stray.set_external_model(Square())
    m.inactive_parent.deactivate()
    with pytest.raises(ValueError, match=r"inactive_parent\.stray.*Deactivate"):
        get_coupled_cyipopt_solver(m)
    m_first = halite_model("first_order")
    m_first.live = ExternalGreyBoxBlock()
    m_first.live.set_external_model(Square())
    m_first.inactive_parent = p.Block()
    m_first.inactive_parent.stray = ExternalGreyBoxBlock()
    m_first.inactive_parent.stray.set_external_model(Square())
    m_first.inactive_parent.deactivate()
    with pytest.raises(ValueError, match=r"inactive_parent\.stray.*Deactivate"):
        get_coupled_cyipopt_solver(m_first)
    m.inactive_parent.stray.deactivate()
    assert get_coupled_cyipopt_solver(m).options.get("hessian_approximation", "exact") == "exact"


def test_options_without_epcsaft_blocks() -> None:
    upstream = list(signature(get_cyipopt_watertap_solver).parameters.values())
    params = list(signature(get_coupled_cyipopt_solver).parameters.values())
    assert params[0].name == "model"
    assert [param.name for param in params[1:-1]] == [param.name for param in upstream]
    assert params[-1].name == "reaktoro" and params[-1].kind == Parameter.KEYWORD_ONLY
    for param, up in zip(params[1:-1], upstream, strict=True):
        if param.name != "limited_memory":
            assert param.default == up.default

    m = p.ConcreteModel()
    options = get_coupled_cyipopt_solver(m).options
    assert options.get("hessian_approximation", "exact") == "exact"
    assert options.tol == options.constr_viol_tol == 1e-8
    assert options.dual_inf_tol == 0.1
    assert options.acceptable_iter == options.bound_relax_factor == 0
    assert options.acceptable_tol == options.tol / 10
    assert options.acceptable_constr_viol_tol == options.constr_viol_tol / 10
    assert options.acceptable_dual_inf_tol == options.dual_inf_tol / 10
    options = get_coupled_cyipopt_solver(
        m,
        limited_memory=True,
        scalar_type="scalar2",
        max_iter=8,
        linear_solver="ma27",
        pivtol=1e-5,
        pivtolmax=0.01,
        solver_options={"print_level": 2},
    ).options
    assert (options.hessian_approximation, options.limited_memory_initialization) == (
        "limited-memory",
        "scalar2",
    )
    assert (options.max_iter, options.ma27_pivtol, options.ma27_pivtolmax, options.print_level) == (
        8,
        1e-5,
        0.01,
        2,
    )
    for option in ("acceptable_iter", "bound_relax_factor"):
        with pytest.raises(ValueError, match=option):
            get_coupled_cyipopt_solver(m, solver_options={option: 1})


def test_asl_registration(monkeypatch: pytest.MonkeyPatch) -> None:
    m = p.ConcreteModel()
    lib = str(asl_library())
    monkeypatch.setenv("AMPLFUNC", "first\ncommon\nfirst")
    monkeypatch.setenv("PYOMO_AMPLFUNC", "common\nthird")
    for _ in range(2):
        get_coupled_cyipopt_solver(m)
        assert os.environ["AMPLFUNC"].splitlines() == ["first", "common", "third", lib]
    monkeypatch.setattr(AmplInterface, "available", lambda: False)
    with pytest.raises(RuntimeError, match="libpynumero_ASL.*idaes get-extensions"):
        get_coupled_cyipopt_solver(m)


def test_engine_only_inspect_and_solve_without_reaktoro() -> None:
    script = """
import inspect
import sys
sys.modules["reaktoro_pse"] = None
sys.modules["watertap_solvers"] = None

import epcsaft as engine
from epcsaft import equilibrium as eq
from epcsaft.pynumero import EquilibriumPyomoNLP
import pyomo.environ as p
from pyomo.contrib.pynumero.interfaces.pyomo_nlp import PyomoNLP

from engine_inputs import NACL, halite_declaration, packet_root
from epcsaft_pse import EpcsaftBlock, adapt_mscontactor, get_coupled_cyipopt_solver, mscontactor_reactions
from equilibrium_cases import liquids

sig = inspect.signature(get_coupled_cyipopt_solver)
assert "model" in sig.parameters and "reaktoro" in sig.parameters

# 1. Engine-only property solve without Reaktoro.
u = p.units
m_prop = p.ConcreteModel()
m_prop.molality = p.Var(initialize=4.0, units=u.mol / u.kg)
m_prop.brine = EpcsaftBlock(
    model=engine.Mixture(engine.Parameters.from_packets(packet_root(), [("held-2014-strategy2/1", NACL)])),
    state={"temperature": 298.15, "pressure": 101325.0},
    composition={ion: m_prop.molality for ion in NACL[1:]},
    counter_ion="chloride-anion",
    outputs={("saturation_index", "halite"): None},
    **halite_declaration(version=1),
)
m_prop.brine.initialize()
m_prop.brine.outputs["saturation_index", "halite"].fix(0.0)
res_prop, nlp_prop = get_coupled_cyipopt_solver(m_prop).solve(m_prop, return_nlp=True)
assert type(nlp_prop) is PyomoNLP
assert res_prop.solver.termination_condition == p.TerminationCondition.optimal
assert abs(p.value(m_prop.molality) - 6.29890460910619) <= 1e-8 * 6.29890460910619

# 2. Engine-only exact equilibrium solve without Reaktoro (uses EquilibriumPyomoNLP).
case = liquids()
target = eq.solve_equilibrium(case.model, case.problem)
assert target.success
expected_org_water = target.amounts[0] * target.phase_mole_fractions(0)[0]
m_eq = p.ConcreteModel()
m_eq.iso = p.Var(initialize=0.315, bounds=(0.25, 0.36), units=u.mol)
m_eq.b = EpcsaftBlock(
    mode="equilibrium",
    derivatives="exact",
    basis="mol",
    model=case.model,
    problem=case.problem,
    state={"temperature": 298.15, "pressure": 1e5},
    composition={"water": 0.7, "isobutanol": m_eq.iso},
    outputs={("phase_comp_amount", ("organic", "water")): None},
    **case.options,
)
m_eq.b.initialize()
m_eq.b.outputs["phase_comp_amount", ("organic", "water")].fix(expected_org_water)
res_eq, nlp_eq = get_coupled_cyipopt_solver(m_eq, tol=1e-12, constr_viol_tol=1e-12).solve(m_eq, return_nlp=True)
assert isinstance(nlp_eq, EquilibriumPyomoNLP)
assert res_eq.solver.termination_condition == p.TerminationCondition.optimal
assert abs(p.value(m_eq.iso) - 0.3) <= 1e-10 * 0.3
assert m_eq.b.audit()["cold"]["status"] == "same"

# 3. Requesting Reaktoro when absent fails clearly naming the extra.
try:
    get_coupled_cyipopt_solver(m_prop, reaktoro=True)
except ModuleNotFoundError as exc:
    assert "epcsaft-pse[reaktoro]" in str(exc), exc
else:
    raise AssertionError("Expected ModuleNotFoundError when reaktoro=True and reaktoro_pse is absent")
"""
    env = os.environ.copy()
    existing_path = env.get("PYTHONPATH", "")
    paths = [SRC_ROOT, TESTS_ROOT, *([existing_path] if existing_path else [])]
    env["PYTHONPATH"] = os.pathsep.join(paths)
    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 0, result.stderr
