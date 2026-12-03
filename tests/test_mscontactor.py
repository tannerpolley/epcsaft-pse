"""One reactive liquid-liquid contact and a countercurrent cascade on Engine case E4."""

import gc
import subprocess
import sys
import weakref
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyomo.environ as p  # type: ignore[import-untyped]
import pytest
from epcsaft import equilibrium as eq
from equilibrium_cases import D1, Case, T, reacting
from idaes.core import (  # type: ignore[import-untyped]
    Component,
    FlowDirection,
    FlowsheetBlock,
    LiquidPhase,
    MaterialFlowBasis,
    PhysicalParameterBlock,
    StateBlock,
    StateBlockData,
    declare_process_block_class,
)
from idaes.core.util import scaling as iscale  # type: ignore[import-untyped]
from idaes.core.util.model_statistics import degrees_of_freedom  # type: ignore[import-untyped]
from idaes.models.unit_models import MSContactor  # type: ignore[import-untyped]
from pyomo.common.config import ConfigValue  # type: ignore[import-untyped]
from pyomo.util.check_units import assert_units_consistent  # type: ignore[import-untyped]

from epcsaft_pse import (
    adapt_mscontactor,
    get_coupled_cyipopt_solver,
    mscontactor_reactions,
)
from epcsaft_pse.mscontactor import _imposed_rows

u = p.units
AQ, ORG = "aqueous", "organic"
KEYS = {"HAc": D1[5], "H2O": D1[6]}
if TYPE_CHECKING:

    class StreamParameters(PhysicalParameterBlock): ...

    class StreamState(StateBlock): ...


@declare_process_block_class("StreamParameters")
class StreamParameterData(PhysicalParameterBlock):
    CONFIG = PhysicalParameterBlock.CONFIG()
    CONFIG.declare("phase", ConfigValue())
    CONFIG.declare("components", ConfigValue(default=D1))

    def build(self) -> None:
        super().build()
        self.add_component(self.config.phase, LiquidPhase())
        for j in self.config.components:
            self.add_component(j, Component())
        self._state_block_class = StreamState

    @classmethod
    def define_metadata(cls, obj: Any) -> None:
        obj.add_default_units({"time": u.s, "length": u.m, "mass": u.kg, "amount": u.mol, "temperature": u.K})


@declare_process_block_class("StreamState", block_class=StateBlock)
class StreamStateData(StateBlockData):
    def build(self) -> None:
        super().build()
        self.flow = p.Var(self.component_list, units=u.mol / u.s, initialize=0)
        self.temperature = p.Var(units=u.K, initialize=T)
        self.pressure = p.Var(units=u.Pa, initialize=1e5)

    def define_state_vars(self) -> dict[str, Any]:
        return {"flow": self.flow, "temperature": self.temperature, "pressure": self.pressure}

    def get_material_flow_basis(self) -> Any:
        return MaterialFlowBasis.molar

    def get_material_flow_terms(self, phase: str, j: str) -> Any:
        return self.flow[j]

    def get_enthalpy_flow_terms(self, phase: str) -> Any:
        return 0 * u.W


def contactor(
    elements: int,
    settings: dict[str, Any] | None = None,
    *,
    predeclare: bool = False,
    scale: float = 1.0,
) -> tuple[Case, Any]:
    case = reacting()
    m = p.ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    streams = {}
    # Split the Table S1 bulk feed between the two inlets: the aqueous feed carries
    # the salt and most of the water, while most of the butanol enters at the far end.
    partition = dict(zip(D1, (0.85, 0.05, 0.99, 0.99, 0, 0, 0), strict=True))
    for s in (AQ, ORG):
        props = StreamParameters(phase="Aq" if s == AQ else "Org")
        m.fs.add_component(s + "_params", props)
        streams[s] = {
            "property_package": props,
            "has_energy_balance": False,
            "has_pressure_balance": s == AQ,
            "flow_direction": FlowDirection.forward if s == AQ else FlowDirection.backward,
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
            f = partition[j]
            n = scale * amount * (f if s == AQ else 1 - f)
            inlet.flow[j].fix(n)
            for state in states.values():
                state.flow[j].set_value(n)
        inlet.temperature.fix(T if s == AQ else T + 10)
        inlet.pressure.fix(1e5 if s == AQ else 1.1e5)
    m.fs.temperature = p.Var(units=u.K, initialize=T)
    m.fs.temperature.fix()
    return case, m


def attach(case: Case, m: Any, **changes: Any) -> Any:
    kwargs = case.options | {"temperature": m.fs.temperature, "reaction_keys": KEYS} | changes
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
        ({AQ: {"has_pressure_balance": False}}, {}, "aqueous feed and pressure balance"),
        ({AQ: {"has_feed": False}}, {}, "aqueous feed and pressure balance"),
        ({}, {"reaction_keys": {"HAc": D1[5], "H2O": D1[5]}}, "Repeated reaction key"),
        ({}, {"reaction_keys": {"HAc": D1[2], "H2O": D1[6]}}, "Singular"),
        ({}, {"identity_component": D1[1]}, r"1-butanol: x\[aqueous\]=.*x\[organic\]="),
    ],
)
def test_refusals(settings: dict[str, Any], changes: dict[str, Any], message: str) -> None:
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
