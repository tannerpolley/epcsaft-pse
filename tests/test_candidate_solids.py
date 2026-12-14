"""Opt-in v10 candidate switching, including two chloride sinks on one liquid port."""

from dataclasses import replace
from math import log
from typing import Any

import pyomo.environ as p  # type: ignore[import-untyped]
import pytest
from equilibrium_cases import CL, NA, WATER, K, salts
from test_conserved_properties import flowsheet
from test_equilibrium import block
from test_mscontactor_flows import _mol_flow, _solve_coupled
from test_mscontactor_solids import _case, _snapshot

from epcsaft_pse import (
    EpcsaftBlock,
    SaturationBranchError,
    adapt_mscontactor,
    check_saturation_branch,
    check_solid_branches,
)
from epcsaft_pse._capabilities import supports_candidate_solids, supports_phase_enthalpy
from epcsaft_pse.examples._salt_inputs import mixed_salt_declaration

SALTS = ("halite", "sylvite")
PATH = [(1, 1), (8, 1), (8, 4), (1, 8), (1, 1)]


def _params(*, omit_sylvite: bool = False) -> Any:
    case = salts(True)
    chloride = {CL: 1, "halite": 1}
    if not omit_sylvite:
        chloride["sylvite"] = 1
    return flowsheet(
        model=case.model, problem=case.problem, candidate_solids=True,
        inventories={"W": {WATER: 1}, "Na": {NA: 1, "halite": 1}, "Cl": chloride},
        engine_controls=("W", "Na", "Cl"),
        feed_matrix={WATER: [1, 0, 0], NA: [0, 1, 0], K: [0, -1, 1], CL: [0, 0, 1]},
        phases={"brine": "Liq", "halite": "Sol", "sylvite": "Sol"},
    )


def test_conserved_candidates_switch_on_one_record() -> None:
    if not supports_candidate_solids():
        with pytest.raises(ValueError, match="requires Engine v10"):
            _params()
        return
    m = _params()
    params = m.fs.params
    m.fs.state = params.build_state_block([0], has_phase_equilibrium=True, defined_state=True)
    state = m.fs.state[0]
    assert not params._guard and "epcsaft.asl.equilibrium.v10" in params.record
    for na, k in PATH:
        state.flow_mol_comp["Na"].fix(na)
        state.flow_mol_comp["Cl"].fix(na + k)
        state.initialize_state()
        check_saturation_branch(m)
        audit = state.audit()
        assert audit["cold"]["status"] == "same", audit
        assert max(map(abs, audit["inventory_residuals"].values())) <= 1e-12 * (na + k)
        true = state.flow_mol_phase_comp_true
        for j, s, n in ((NA, "halite", na), (K, "sylvite", k)):
            entry = audit["candidates"][s]
            assert entry["status"] == "passed"
            assert (entry["branch"] == "present") == (n > 1)
            assert true["Sol", s].value + true["Liq", j].value == pytest.approx(n, rel=1e-12)
        assert true["Liq", CL].value + p.value(state.flow_mol_phase_comp["Sol", "Cl"]) == pytest.approx(na + k, rel=1e-12)
        print("SLE", na, k, audit["candidates"])
    state.flow_mol_phase_comp_true["Sol", "halite"].set_value(0.1)
    with pytest.raises(SaturationBranchError, match="candidate solid replay"):
        check_saturation_branch(m)


def test_candidate_chloride_projection_and_replay() -> None:
    if not supports_candidate_solids():
        with pytest.raises(ValueError, match="requires Engine v10"):
            _params(omit_sylvite=True)
        return
    with pytest.raises(ValueError, match="Inventory Cl.*sylvite"):
        _params(omit_sylvite=True)
    m = _params()
    params = m.fs.params
    m.fs.state = params.build_state_block([0], has_phase_equilibrium=True, defined_state=True)
    state = m.fs.state[0]
    state.flow_mol_comp["Na"].fix(8)
    state.flow_mol_comp["Cl"].fix(12)
    state.initialize_state()
    check_saturation_branch(m)
    # Corrupt the projection after admission. Cold replay sees an unchanged Engine solution.
    del params._inventories["Cl"]["sylvite"]
    audit = state.audit()
    assert audit["cold"]["status"] == "same"
    assert audit["inventory_residuals"]["Cl"] == pytest.approx(2.14414, abs=5e-6)
    with pytest.raises(SaturationBranchError, match="inventory Cl residual"):
        check_saturation_branch(m)


def test_candidate_rows_strict_absence_and_index_units() -> None:
    case = salts(True)
    if not supports_candidate_solids():
        with pytest.raises(ValueError, match="requires Engine v10"):
            block(case, candidate_solids=True)
        return
    feed = case.feed | {NA: 1.0, K: 1.0, CL: 2.0}
    outputs = {(key, s): None for s in SALTS for key in ("solid_amount", "solid_saturation_index")}
    b = block(case, candidate_solids=True, composition=feed, outputs=outputs).b
    args = [*b._equilibrium.args]
    for i, s in enumerate(SALTS):
        f, g, h = b.solid_amount.evaluate_fgh([*args, str(i)], fgh=2)
        assert f == 0 and g[:5] == [0] * 5 and h[:15] == [0] * 15
        si = b.outputs["solid_saturation_index", s].value
        assert si < 0
        assert b.audit()["candidates"][s]["log_supersaturation"] == pytest.approx(si * log(10), rel=1e-10)


@pytest.mark.parametrize("mass", [False, True])
def test_vl_shared_chloride_and_branch_replay(mass: bool) -> None:
    m, cfg = _case(1, mass=mass)
    unit = m.fs.unit
    cfg["problem"] = replace(cfg["problem"], solids=mixed_salt_declaration()["solids"])
    before = _snapshot(unit)
    if not supports_candidate_solids():
        with pytest.raises(ValueError, match="requires Engine v10"):
            adapt_mscontactor(unit, **cfg, candidate_solids=True)
        assert _snapshot(unit) == before
        return
    mw = cfg["molar_masses"]
    for i, (na, k) in enumerate(PATH):
        for j, amount in ((NA, na), (K, k), (CL, na + k)):
            unit.liquid_inlet_state[0].flow[j].fix(amount * (mw[j] if mass else 1))
        if not i:
            adapt_mscontactor(unit, **cfg, candidate_solids=True)
        stage = unit.equilibrium_stages[0, 1]
        _solve_coupled(m)
        check_solid_branches(m)
        halite, sylvite = (stage.solid_removal[s].value for s in SALTS)
        print("VL", mass, na, k, halite, sylvite)
        assert (halite > 1e-10, sylvite > 1e-10) == (na > 1, k > 1)
        for j, n, sink in ((NA, na, halite), (K, k, sylvite), (CL, na + k, halite + sylvite)):
            fluid = _mol_flow(unit.liquid[0, 1], j, unit.flow_basis, mw)
            assert abs(n - fluid - sink) <= 1e-12 * n
    stage.solid_removal["halite"].set_value(0.1)
    with pytest.raises(SaturationBranchError, match="complementarity"):
        check_solid_branches(m)


def test_solid_caloric_outlets_sum_to_system_on_the_same_record() -> None:
    from epcsaft_pse.examples.crystallizer import _halite_energy_balance

    m = p.ConcreteModel()
    _halite_energy_balance(m)
    cfg = m.halite.config
    outputs = {("phase_enthalpy", "brine"): None, ("solid_enthalpy", "halite"): None}

    def add_outlets() -> None:
        m.outlets = EpcsaftBlock(
            model=cfg.model, problem=cfg.problem, state=cfg.state, mode="equilibrium",
            composition=cfg.composition, counter_ion=CL, basis="mol", outputs=outputs,
        )

    if not supports_phase_enthalpy():
        with pytest.raises(ValueError, match="requires a newer Engine"):
            add_outlets()
        return
    add_outlets()
    m.outlets.initialize()
    assert m.outlets.outputs["solid_enthalpy", "halite"].value != 0
    assert sum(v.value for v in m.outlets.outputs.values()) == pytest.approx(
        m.halite.outputs["system_enthalpy", None].value, rel=1e-12
    )
    assert m.outlets.audit()["cold"]["status"] == "same"
