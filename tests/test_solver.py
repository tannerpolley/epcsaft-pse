"""S4 halite saturation at 298.15 K and 101325 Pa, on a one kg water basis."""

import os
import subprocess
import sys
from inspect import signature
from typing import Any

import epcsaft as engine
import numpy as np
import pyomo.environ as p  # type: ignore[import-untyped]
import pytest
from engine_inputs import NACL, halite_declaration, packet_root
from epcsaft import equilibrium as eq
from epcsaft.idaes import asl_library
from pyomo.contrib.pynumero.asl import AmplInterface  # type: ignore[import-untyped]
from pyomo.contrib.pynumero.interfaces.external_grey_box import (  # type: ignore[import-untyped]
    ExternalGreyBoxBlock,
    ExternalGreyBoxModel,
)
from reaktoro_pse.core.util_classes.cyipopt_solver import get_cyipopt_watertap_solver  # type: ignore[import-untyped]
from reaktoro_pse.reaktoro_block import ReaktoroBlock  # type: ignore[import-untyped]
from scipy.sparse import coo_matrix  # type: ignore[import-untyped]

from epcsaft_pse import EpcsaftBlock, get_coupled_cyipopt_solver

T = 298.15  # K
P = 101325.0  # Pa
SI = ("saturation_index", "halite")
u = p.units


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
    solve_saturation(halite_model("exact", version=1), 6.29890460910619)


def test_halite_with_toy_grey_box(v2_saturation: float) -> None:
    roots = []
    for order, external in (("exact", SquareWithHessian()), ("first_order", Square())):
        m = halite_model(order)
        m.square = p.Var(initialize=16)
        m.grey = ExternalGreyBoxBlock()
        m.grey.set_external_model(external, inputs=[m.molality], outputs=[m.square])
        m.objective = p.Objective(expr=m.square)
        roots.append(solve_saturation(m, v2_saturation))
        assert p.value(m.square) == pytest.approx(v2_saturation**2, rel=1e-8)
    assert roots[0] == pytest.approx(roots[1], rel=1e-8)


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
    upstream = signature(get_cyipopt_watertap_solver)
    assert list(signature(get_coupled_cyipopt_solver).parameters.values())[1:] == list(
        upstream.parameters.values()
    )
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


def test_core_import_without_reaktoro() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                'import sys\nsys.modules["reaktoro_pse"] = None\n'
                "from epcsaft_pse import EpcsaftBlock, adapt_mscontactor, mscontactor_reactions"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
