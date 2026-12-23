"""Synthetic solvent loading, aqueous return and organic recycle at 298.15 K."""

from dataclasses import replace
from math import log
from typing import Any, Literal

import pyomo.environ as p  # type: ignore[import-untyped]
import pytest
from epcsaft import equilibrium as eq
from equilibrium_cases import reacting
from idaes.core import FlowsheetBlock  # type: ignore[import-untyped]
from idaes.core.util import scaling as iscale  # type: ignore[import-untyped]
from idaes.core.util.model_statistics import degrees_of_freedom  # type: ignore[import-untyped]
from idaes.models.unit_models import MSContactor  # type: ignore[import-untyped]
from pyomo.core.expr.numeric_expr import ExternalFunctionExpression  # type: ignore[import-untyped]
from pyomo.core.expr.visitor import identify_components  # type: ignore[import-untyped]
from pyomo.util.check_units import assert_units_consistent  # type: ignore[import-untyped]

from epcsaft_pse._contactor import circuit
from epcsaft_pse.examples.reactive_sx import (
    ACETATE,
    ACID,
    AQ,
    BUTANOL,
    NA,
    OH,
    ORG,
    REACTION_KEYS,
    SPECIES,
    WATER,
    H,
    P,
    StreamParameters,
    T,
)
from epcsaft_pse.mscontactor import SXSection, adapt_mscontactor, initialize_sx_circuit

SUPPORT = {AQ: (WATER, NA, ACETATE, ACID, H, OH), ORG: (BUTANOL, ACID)}
OPTIONS = {"tol": 1e-12, "constr_viol_tol": 1e-12}


def _circuit(order: str) -> tuple[Any, list[SXSection], list[Any]]:
    case = reacting()
    m = p.ConcreteModel()
    m.fs = fs = FlowsheetBlock(dynamic=False)
    fs.aq = StreamParameters(phase="Aq", components=SUPPORT[AQ])
    fs.org = StreamParameters(phase="Org", components=SUPPORT[ORG])
    fs.links = p.ConstraintList()
    sections: list[SXSection] = []
    assert not isinstance(case.problem.phases, eq.Discover)
    phases = []
    for phase in case.problem.phases:
        assert isinstance(phase.composition_guess, tuple)
        guess = [phase.composition_guess[SPECIES.index(j)] for j in SUPPORT[phase.name]]
        phases.append(replace(phase, support=SUPPORT[phase.name], composition_guess=[x / sum(guess) for x in guess]))
    acid, water = case.problem.reactions
    # Synthetic pK values exercise different reaction laws, not fitted chemistry.
    for name, ratio, pk in (
        ("extraction", 1.0, 4.8),
        ("scrub", 0.7, 4.7),
        ("strip", 1.5, None),
        ("regeneration", 0.5, 4.6),
    ):
        unit = MSContactor(
            number_of_finite_elements=1,
            streams={
                AQ: {"property_package": fs.aq, "has_energy_balance": False, "has_pressure_balance": False},
                ORG: {"property_package": fs.org, "has_energy_balance": False, "has_pressure_balance": False},
            },
        )
        fs.add_component(name, unit)
        feed = {j: ratio * case.feed[j] for j in SUPPORT[AQ]}
        feed[ACID] = 0.02 if name == "extraction" else 0.0
        solvent = {BUTANOL: case.feed[BUTANOL], ACID: 0.01}
        for inlet, flows in ((unit.aqueous_inlet_state[0], feed), (unit.organic_inlet_state[0], solvent)):
            inlet.temperature.fix(T)
            inlet.pressure.fix(P)
            for j, flow in flows.items():
                inlet.flow[j].fix(flow)
        # The strip permits only water dissociation and neutral acid transfer.
        reactions = [water]
        if pk is not None:
            law = eq.ReactionLogPolynomial(-pk * log(10), 0, 0, 0, T, T, T, name)
            reactions.insert(0, replace(acid, correlation=law))
        problem = replace(case.problem, phases=phases, reactions=reactions)
        keys: dict[str | int, str] = {r.name: REACTION_KEYS[r.name] for r in reactions}
        adapter = adapt_mscontactor(
            unit, model=case.model, problem=problem, pressure=P, temperature=T,
            reaction_keys=keys, derivatives=order, **case.options,
        )
        feeds = []
        if sections:
            previous = sections[-1].equilibrium.stages.parent_block()
            for j in SUPPORT[ORG]:
                dest = unit.organic_inlet_state[0].flow[j]
                dest.unfix()
                feeds.append(fs.links.add(dest == previous.organic[0, 1].flow[j]))
        sections.append(SXSection(adapter, feeds))

    # Conserved carrier circulation is specified once. Only acid partitions.
    org = fs.extraction.organic_inlet_state[0].flow[ACID]
    org.unfix()
    tears = [fs.links.add(org == fs.regeneration.organic[0, 1].flow[ACID])]
    for j in SUPPORT[AQ]:
        dest = fs.extraction.aqueous_inlet_state[0].flow[j]
        makeup = dest.value * p.units.mol / p.units.s
        dest.unfix()
        tears.append(fs.links.add(dest == makeup + 0.1 * fs.scrub.aqueous[0, 1].flow[j]))
    return m, sections, tears


@pytest.mark.parametrize(("solver", "order"), [("ipopt", "first_order"), ("cyipopt", "exact")])
def test_closed_sx_circuit(
    solver: Literal["ipopt", "cyipopt"], order: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    m, sections, tears = _circuit(order)
    assert_units_consistent(m)
    assert degrees_of_freedom(m) == 0
    solve = circuit._solve
    records: dict[str, str] = {}
    sweeps = []
    expected: list[float] = []

    def check_anchors(engine: Any, block: Any) -> Any:
        if block is m:
            for section in sections:
                stage = section.equilibrium.stages[0, 1].equilibrium
                rows = stage._equilibrium
                assert rows.record is not records[stage.name]
                assert rows.problem.feed.values == rows.problem_at_inputs(stage.config.problem).feed.values
                for row in stage.output_constraints.values():
                    call, = identify_components(row.body, {ExternalFunctionExpression})
                    assert call.args[-3] is rows.record
        elif block is m.fs.extraction and expected:
            # Both phases use the same previous sweep, with no in-place feedback.
            assert [p.value(row.expr.arg(0)) for row in tears] == pytest.approx(expected)
        if block is not m:
            stage = block.equilibrium_stages[0, 1].equilibrium
            records[stage.name] = stage._equilibrium.record
            sweeps.append(block.local_name)
        result = solve(engine, block)
        if block is m.fs.regeneration:
            expected[:] = [0.2 * p.value(row.expr.arg(0)) + 0.8 * p.value(row.expr.arg(1)) for row in tears]
        return result

    monkeypatch.setattr(circuit, "_solve", check_anchors)
    result = initialize_sx_circuit(m, sections, tears=tears, solver=solver, solver_options=OPTIONS)
    assert p.check_optimal_termination(result.solution)
    assert result.iterations > 1 and result.tear_residual <= 1e-9
    assert sweeps == ["extraction", "scrub", "strip", "regeneration"] * result.iterations
    assert degrees_of_freedom(m) == 0
    material = charge = 0.0
    volumes = []
    for section in sections:
        unit = section.equilibrium.stages.parent_block()
        volumes.append(p.value(section.equilibrium.stages[0, 1].Q_o))
        for stream in (AQ, ORG):
            for row in getattr(unit, stream + "_material_balance").values():
                material = max(material, abs(p.value(row.body - row.lower)))
        aq = unit.aqueous[0, 1].flow
        charge = max(charge, abs(p.value(aq[NA] + aq[H] - aq[ACETATE] - aq[OH])))
    for row in m.fs.links.values():
        assert row.active and not row.expr.arg(0).fixed
        material = max(material, abs(p.value(row.body - row.lower)))
    for j in SUPPORT[ORG]:
        material = max(material, abs(p.value(
            m.fs.regeneration.organic[0, 1].flow[j] - m.fs.extraction.organic_inlet_state[0].flow[j]
        )))
    print(solver, order, result.iterations, result.tear_residual, material, charge, volumes)
    assert volumes[0] > volumes[1] > volumes[2] > volumes[3]
    assert material <= 1e-9
    assert charge <= 1e-9


def test_infeasible_circuit() -> None:
    m, sections, tears = _circuit("first_order")
    unit = m.fs.extraction
    unit.makeup = p.Var(initialize=0, bounds=(None, 0), units=p.units.mol / p.units.s)
    unit.required_makeup = p.Constraint(expr=unit.makeup == 1 * p.units.mol / p.units.s)
    iscale.set_scaling_factor(unit.required_makeup, 7)
    with pytest.raises(RuntimeError) as exc:
        initialize_sx_circuit(m, sections, tears=tears, solver_options=OPTIONS)
    print(str(exc.value))
    assert "fs.extraction: termination=infeasible" in str(exc.value)
    assert "DOF=0" in str(exc.value)
    assert all(row.active and not row.expr.arg(0).fixed for row in m.fs.links.values())
    assert "required_makeup=7 (violation=1, scale=7)" in str(exc.value)


def test_tear_limit_restores_connections() -> None:
    m, sections, tears = _circuit("first_order")
    iscale.set_scaling_factor(tears[0], 100)
    with pytest.raises(RuntimeError, match="tear iteration limit") as exc:
        initialize_sx_circuit(m, sections, tears=tears, max_iterations=1, solver_options=OPTIONS)
    mismatch = abs(p.value(tears[0].body)) * 100
    assert f"tear mismatch={mismatch:.6g}" in str(exc.value)
    assert all(row.active and not row.expr.arg(0).fixed for row in m.fs.links.values())
