"""S8c. Countercurrent material balances, native replay and Table S1 deviations."""

from dataclasses import replace
from math import fsum
from statistics import fmean
from typing import Any

import pyomo.environ as p  # type: ignore[import-untyped]
import pytest
from epcsaft import equilibrium as eq
from idaes.core.util.model_statistics import degrees_of_freedom  # type: ignore[import-untyped]
from pyomo.util.check_units import assert_units_consistent  # type: ignore[import-untyped]

from epcsaft_pse.examples import reactive_sx as sx

# Independent inventories of the two D1 dissociations. The proton condition has zero inlet.
INVENTORIES = {
    "sodium": {sx.NA: 1},
    "acetate": {sx.ACETATE: 1, sx.ACID: 1},
    "butanol": {sx.BUTANOL: 1},
    "water": {sx.WATER: 1, sx.OH: 1},
    "proton condition": {sx.ACID: 1, sx.H: 1, sx.OH: -1},
}


@pytest.fixture(scope="module")
def run() -> sx.ExtractionResult:
    return sx.main()


def _conservation(inlets: tuple[Any, Any], outlets: tuple[Any, Any]) -> tuple[float, float]:
    residuals = []
    for name, row in INVENTORIES.items():
        incoming = [coefficient * state.flow[j]() for state in inlets for j, coefficient in row.items()]
        outgoing = [coefficient * state.flow[j]() for state in outlets for j, coefficient in row.items()]
        residual = abs(fsum([*incoming, *(-n for n in outgoing)]))
        scale = abs(fsum(incoming)) or fsum(map(abs, incoming + outgoing))
        assert residual <= 1e-10 * scale, (name, residual, scale)
        residuals.append((residual, residual / scale if scale else 0))
    return max(r for r, _ in residuals), max(r for _, r in residuals)


def test_cascade_recoveries_and_conservation(run: sx.ExtractionResult) -> None:
    m = run.model
    unit = m.fs.unit
    assert run.termination == "optimal"
    assert_units_consistent(m)
    assert degrees_of_freedom(m) == 0
    assert list(unit.elements) == [1, 2, 3, 4, 5]
    inlets = unit.aqueous_inlet_state[0], unit.organic_inlet_state[0]
    raffinate, extract = outlets = unit.aqueous[0, 5], unit.organic[0, 1]
    assert tuple(fsum(state.flow[j]() for j in sx.SPECIES) for state in outlets) == pytest.approx(
        (0.701422645504, 0.298577354535), rel=1e-10, abs=0
    )
    assert (raffinate.flow[sx.BUTANOL](), extract.flow[sx.WATER]()) == pytest.approx(
        (0.00310365518941, 0.136180668754), rel=1e-10, abs=0
    )
    assert extract.flow[sx.NA]() / fsum(s.flow[sx.NA]() for s in inlets) == pytest.approx(
        0.01034306105155, rel=1e-10, abs=0
    )
    assert (raffinate.flow[sx.ACID](), extract.flow[sx.ACID]()) == pytest.approx(
        (1.83628925138e-7, 3.49952308201e-7), rel=1e-10, abs=0
    )
    print("Cascade worst absolute and scaled inventory residuals", _conservation(inlets, outlets))


@pytest.mark.parametrize("e", [1, 2, 3, 4, 5])
def test_stage_conservation_and_native_replay(run: sx.ExtractionResult, e: int) -> None:
    unit = run.model.fs.unit
    aq = unit.aqueous_inlet_state[0] if e == 1 else unit.aqueous[0, e - 1]
    org = unit.organic_inlet_state[0] if e == 5 else unit.organic[0, e + 1]
    outlets = unit.aqueous[0, e], unit.organic[0, e]
    balance = _conservation((aq, org), outlets)
    block = run.adapter.stages[0, e].equilibrium
    assert block.derivatives == "exact" and len(block.outputs) == 9
    # Use the converged stream amounts directly, including the charged species that ASL eliminates.
    feed = {j: p.value(aq.flow[j] + org.flow[j]) for j in sx.SPECIES}
    problem = replace(
        block.config.problem, T=outlets[0].temperature(), P=outlets[0].pressure(), feed=eq.Amounts(feed)
    )
    native = eq.solve_equilibrium(block.config.model, problem)
    assert native.success and native.requested_tolerance_met, native.message
    assert native.phase_count == 2 and all(n > 0 for n in native.amounts)
    expected = {}
    charge_errors = []
    replay_errors = []
    for i, (phase, state) in enumerate(zip(sx.PHASES, outlets, strict=True)):
        assert state.temperature() == sx.T and state.pressure() == sx.P
        flows = [state.flow[j]() for j in sx.SPECIES]
        charges = [z * n for z, n in zip(block.config.model.parameters.charge_numbers, flows, strict=True)]
        charge = abs(fsum(charges))
        charge_scale = fsum(map(abs, charges))
        assert charge <= 1e-10 * charge_scale
        charge_errors.append((charge, charge / charge_scale))
        for j, actual, x in zip(sx.SPECIES, flows, native.phase_mole_fractions(i), strict=True):
            direct = native.amounts[i] * x
            assert actual == pytest.approx(direct, rel=1e-10, abs=0), (e, phase, j)
            replay_errors.append(abs(actual / direct - 1))
            expected["phase_comp_amount", (phase, j)] = direct
    assert {key: v() for key, v in block.outputs.items()} == pytest.approx(
        {key: expected[key] for key in block.outputs}, rel=1e-10, abs=0
    )
    audit = run.audit[0, e]
    assert audit["charge"]["status"] == "passed" and audit["cold"]["status"] == "same", audit
    assert audit["stability"]["status"] == "none found (not a certificate)", audit
    assert len(audit["conserved_outlets"]) == 5
    assert all(row["status"] == "same" for row in audit["conserved_outlets"].values()), audit
    print(
        "Stage", e, "inventory absolute/scaled", balance, "charge absolute/scaled",
        (max(a for a, _ in charge_errors), max(r for _, r in charge_errors)),
        "max relative replay", max(replay_errors),
    )


def test_table_s1_mass_fractions(run: sx.ExtractionResult) -> None:
    assert [tie.row for tie in run.tie_lines] == [1, 2, 3, 4]
    for tie in run.tie_lines:
        assert tie.native.success and tie.native.requested_tolerance_met, tie.native.message
        assert tie.native.convergence.residual <= 1e-10
        assert len(tie.deviations) == 6
    # Preserve the numerical comparison and the observed organic salt underprediction.
    assert [tie.predicted[sx.ORG, "salt"] for tie in run.tie_lines] == pytest.approx(
        [0.0008907207, 0.0016125613, 0.0023970007, 0.0034860361], abs=1e-10, rel=0
    )
    assert [tie.observed[sx.ORG, "salt"] for tie in run.tie_lines] == [0.0015, 0.0024, 0.0033, 0.0041]
    assert fmean(abs(d) for tie in run.tie_lines for d in tie.deviations.values()) == pytest.approx(
        0.0103997324, abs=1e-10, rel=0
    )
    assert run.published_aad == 0.01793
