"""Design v3 S2a: conserved-inventory VLSE package on one shared record, on both IDAES targets.

The Engine case is the PrOMMiS a2d8904 lithium bicarbonate flash (``native_properties.py``
inventories and neutral feed map, ``finishing.flashes()`` options). The S1 record in
``tests/data/prommis_a2d8904_reference.json`` is the oracle: its electrolyte-flash values
come from the pinned-IDAES PrOMMiS run.
"""

import json
from dataclasses import replace
from math import ulp
from pathlib import Path
from typing import Any

import pyomo.environ as pe  # type: ignore[import-untyped]
import pytest
from epcsaft import equilibrium as eq
from epcsaft.examples.li_bicarbonate.model import (
    CL,
    GAS,
    LI,
    NA,
    OH,
    B,
    C,
    H,
    K,
    W,
    case,
)
from epcsaft.idaes import PropertyExternalFunction, asl_library
from equilibrium_cases import liquids as neutral_liquids
from idaes.core import FlowsheetBlock  # type: ignore[import-untyped]
from idaes.core.util.model_statistics import degrees_of_freedom  # type: ignore[import-untyped]
from idaes.models.unit_models import HeatExchanger  # type: ignore[import-untyped]
from pyomo.util.check_units import assert_units_consistent  # type: ignore[import-untyped]
from released_units import FLASH, phase_flash

import epcsaft_pse.equilibrium as equilibrium_module
from epcsaft_pse import ConservedEquilibriumParameterBlock
from epcsaft_pse.equilibrium import feed_amounts

REF = json.loads((Path(__file__).parent / "data" / "prommis_a2d8904_reference.json").read_text())
FLASH_REF = REF["results"]["0.2.2"]["reference"]["electrolyte_flash"]
OPTIONS = {
    "interaction": REF["definitions"]["electrolyte_flash"]["K_FIT"],
    "nacl": 0.025,
    "kcl": 0.0002,
    "extended_temperature": True,
}
RTOL, ATOL_PER_FEED = 1e-8, 1e-10
OUTLETS = {"Liq": "liq_outlet", "Vap": "vap_outlet", "Sol": "sol_outlet"}
needs_phase_outlet_map = pytest.mark.xfail(
    not FLASH,
    strict=True,
    raises=ValueError,
    reason="IDAES 2.13.0 Flash has no phase_outlet_map; the pinned ebea0f54 job runs this",
)
# PrOMMiS a2d8904 native_properties._projection: true species onto independent balances.
PROJECTION = {
    "water_equivalent": {W: 1, B: 0.5, H: 1.5, OH: 0.5},
    "lithium": {LI: 1, "Li2CO3": 2},
    "carbon": {C: 1, GAS: 1, B: 1, "Li2CO3": 1},
    "sodium": {NA: 1},
    "potassium": {K: 1},
    "chloride": {CL: 1},
}


def neutral_species(q: dict[str, float]) -> dict[str, float]:
    """PrOMMiS a2d8904 native_properties.neutral_species: one neutral column per inventory."""
    carbonate = (q["lithium"] + q["sodium"] + q["potassium"] - q["chloride"]) / 2
    return {
        W: q["water_equivalent"], LI: q["lithium"], C: carbonate, GAS: q["carbon"] - carbonate,
        NA: q["sodium"], K: q["potassium"], CL: q["chloride"],
    }


def vlse(temperature: float, pressure: float) -> dict[str, Any]:
    """Options for the bicarbonation (293.15 K, 5 bar) or decarbonation package."""
    # PrOMMiS finishing.flashes() takes the mixture from the cold case for both flashes.
    engine, _ = case(293.15, 5e5, **OPTIONS)
    _, problem = case(temperature, pressure, **OPTIONS)
    columns = [neutral_species({i: float(i == j) for i in PROJECTION}) for j in PROJECTION]
    return {
        "model": engine,
        "problem": problem,
        "inventories": PROJECTION,
        "engine_controls": tuple(PROJECTION),
        "feed_matrix": {j: [col.get(j, 0.0) for col in columns] for j in engine.component_ids},
        "phases": {"L": "Liq", "V": "Vap", "Li2CO3": "Sol"},
        "identity_component": W,
    }


def flowsheet(**options: Any) -> Any:
    m = pe.ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.params = ConservedEquilibriumParameterBlock(**options)
    return m


def within(actual: float, expected: float, atol: float, label: str) -> None:
    """Design v3 parity |a - b| <= 1e-8|b| + atol, with an exact zero on absent branches."""
    if expected == 0.0:
        assert actual == 0.0, f"{label}: exact-zero branch, got {actual!r}"
    else:
        assert abs(actual - expected) <= RTOL * abs(expected) + atol, f"{label}: {actual!r} vs {expected!r}"


def test_one_record_shared_by_every_state(monkeypatch: pytest.MonkeyPatch) -> None:
    compiled: list[str] = []
    real = eq.asl_record

    def counted(*args: Any, **kwargs: Any) -> str:
        compiled.append(real(*args, **kwargs))
        return compiled[-1]

    monkeypatch.setattr(equilibrium_module.eq, "asl_record", counted)
    m = flowsheet(**vlse(293.15, 5e5))
    params = m.fs.params
    m.fs.first = phase_flash("routing", params, OUTLETS)
    m.fs.second = phase_flash("routing", params, OUTLETS)
    states = [
        s for unit in (m.fs.first, m.fs.second)
        for s in (unit.control_volume.properties_in[0], unit.control_volume.properties_out[0])
    ]
    assert compiled == [params.record]
    assert all(s.equilibrium._equilibrium.record is params.record for s in states)
    assert all(s.equilibrium._equilibrium.args[-1] is params.record for s in states)


def test_build_refuses_a_charged_column_and_a_split_inventory() -> None:
    options = vlse(293.15, 5e5)
    charged = {j: list(row) for j, row in options["feed_matrix"].items()}
    charged[LI][options["engine_controls"].index("lithium")] += 1.0
    with pytest.raises(ValueError, match="column lithium carries net charge"):
        flowsheet(**options | {"feed_matrix": charged})
    with pytest.raises(ValueError, match="exactly one of engine_controls or dependent_inventories"):
        flowsheet(**options | {"dependent_inventories": {"sodium": "Liq"}})


def test_exact_anchor_evaluates_when_the_feed_map_rounds_like_the_engine() -> None:
    """Root cause of the S1 'central result does not match' refusal, and its fix."""
    options = vlse(293.15, 5e5)
    engine, problem = options["model"], options["problem"]
    ids = engine.component_ids
    matrix = [options["feed_matrix"][j] for j in ids]
    anchor = [FLASH_REF["bicarbonation"]["inlet_flow_mol_comp"][k] for k in PROJECTION]
    m = pe.ConcreteModel()
    m.solid = PropertyExternalFunction(library=str(asl_library()), function="epcsaft_equilibrium_solid_amount")
    results = {}
    for name, amounts in (
        ("compensated", {j: sum(a * q for a, q in zip(row, anchor, strict=True)) for j, row in zip(ids, matrix, strict=True)}),
        ("sequential", feed_amounts(ids, [0.0] * len(ids), matrix, anchor)),
    ):
        record = eq.asl_record(
            engine, replace(problem, feed=eq.Amounts(amounts)), eq.Continuation(), [0.0] * len(ids),
            matrix, anchor, ids.index(W), ulp(1.0),
        )
        expr = m.solid(problem.T, problem.P, *anchor, *engine.active_parameter_values, record, "0")
        try:
            results[name] = pe.value(expr)
        except (RuntimeError, ValueError) as error:
            results[name] = str(error)
    # PrOMMiS built its anchor with Python sum(), which compensates rounding.
    assert "central result does not match the compiled system" in str(results["compensated"])
    within(results["sequential"], FLASH_REF["bicarbonation"]["direct_engine_solve_at_anchor"]["solid_amounts_mol"][0],
           0.0, "solid at the exact anchor")


@pytest.mark.parametrize(
    ("name", "point"),
    [
        ("bicarbonation", "anchor"),
        ("bicarbonation", "callback_point"),
        ("decarbonation", "anchor"),
        ("decarbonation", "callback_point"),
        ("native_flash_test_point", "inlet"),
    ],
)
def test_state_reproduces_s1_and_conserves(name: str, point: str) -> None:
    ref = FLASH_REF[name]
    m = flowsheet(**vlse(ref["T_K"], ref["P_Pa"] if name == "decarbonation" else 5e5))
    m.fs.state = m.fs.params.build_state_block([0], has_phase_equilibrium=True, defined_state=True)
    state = m.fs.state[0]
    inlet = dict(ref["inlet_flow_mol_comp"])
    if point == "callback_point":  # S1's own evaluation point: water_equivalent x (1 + 1e-12)
        inlet["water_equivalent"] *= 1 + 1e-12
    for k, n in inlet.items():
        state.flow_mol_comp[k].fix(n)
    state.temperature.fix(ref["T_K"])
    state.pressure.fix(ref["P_Pa"])
    m.fs.state.initialize()
    atol = ATOL_PER_FEED * ref["feed_total"]
    for key, expected in ref["flow_mol_phase_comp_true"].items():
        within(pe.value(state.flow_mol_phase_comp_true[tuple(key.split("|"))]), expected, atol, key)
    for key, expected in ref["flow_mol_phase_comp"].items():
        within(pe.value(state.flow_mol_phase_comp[tuple(key.split("|"))]), expected, atol, key)
    for k, n in inlet.items():
        total = sum(pe.value(state.flow_mol_phase_comp[p, k]) for p in ("Liq", "Vap", "Sol"))
        assert abs(total - n) <= 1e-10 * n, k
    # Phase 1 carry-forward: density, liquid volume and the volumetric basis, to 1e-10 relative.
    for actual, expected in (
        (pe.value(state.dens_mol_liq), ref["dens_mol_liq_mol_m3"]),
        (pe.value(state.flow_vol_phase["Liq"]), ref["liquid_volume_m3"]),
        (m.fs.params.set_volume_basis(state), ref["vol_mol_liq_cm3_mol"]),
    ):
        assert actual == pytest.approx(expected, rel=1e-10, abs=0)
    assert_units_consistent(m)


def _solve(m: Any) -> None:
    result = pe.SolverFactory("ipopt").solve(m, options={"tol": 1e-10})
    pe.assert_optimal_termination(result)


@pytest.mark.parametrize("unit", [pytest.param("flash", marks=needs_phase_outlet_map), "routing"])
def test_phase_routing_units_match_the_pinned_flash_record(unit: str) -> None:
    ref = FLASH_REF["native_flash_test_point"]
    m = flowsheet(**vlse(293.15, 5e5))
    params = m.fs.params
    m.fs.unit = ports = phase_flash(unit, params, OUTLETS)
    cv = m.fs.unit.control_volume
    for k, n in ref["inlet_flow_mol_comp"].items():
        cv.properties_in[0].flow_mol_comp[k].fix(n)
    cv.properties_in[0].temperature.fix(ref["T_K"])
    cv.properties_in[0].pressure.fix(ref["P_Pa"])
    cv.properties_out[0].temperature.fix(ref["T_K"])
    assert degrees_of_freedom(m) == 0
    m.fs.unit.initialize()
    _solve(m)
    atol = ATOL_PER_FEED * ref["feed_total"]
    for phase, port in OUTLETS.items():
        for k in params.component_list:
            expected = ref["flow_mol_phase_comp"][f"{phase}|{k}"]
            within(pe.value(getattr(ports, port).flow_mol_comp[0, k]), expected, atol, f"{port} {k}")
    assert_units_consistent(m)


def test_heat_exchanger_on_liquid_states() -> None:
    m = flowsheet(**vlse(293.15, 5e5))
    params = m.fs.params
    m.fs.hx = hx = HeatExchanger(hot_side={"property_package": params}, cold_side={"property_package": params})
    for port, temperature, scale in ((hx.hot_side_inlet, 363.15, 0.8), (hx.cold_side_inlet, 293.15, 1.0)):
        for k, amount in params.anchor.items():
            port.flow_mol_comp[0, k].fix(scale * amount)
        port.temperature.fix(temperature)
        port.pressure.fix(1e5)
    hx.overall_heat_transfer_coefficient.fix(1000)
    hx.area.fix(0.5)
    assert degrees_of_freedom(m) == 0
    hx.initialize()
    _solve(m)
    # The Phase 1 sensible basis: 4.18 MJ/(m3 K) over the inventory volume of each side.
    cp = 4.18e6 * pe.value(params.vol_mol_liq) * 1e-6  # J/(mol K)
    duty = pe.value(hx.heat_duty[0])
    assert duty > 0
    for side, sign in ((hx.hot_side, -1), (hx.cold_side, 1)):
        inlet, outlet = side.properties_in[0], side.properties_out[0]
        flow = sum(pe.value(x) for x in inlet.flow_mol_comp.values())
        assert sign * flow * cp * pe.value(outlet.temperature - inlet.temperature) == pytest.approx(duty, rel=1e-8)
    assert_units_consistent(m)


def test_neutral_mixture_state_block_builds_and_evaluates() -> None:
    neutral = neutral_liquids()
    water, isobutanol = neutral.model.component_ids
    m = flowsheet(
        model=neutral.model,
        problem=neutral.problem,
        inventories={"W": {water: 1.0}, "B": {isobutanol: 1.0}},
        engine_controls=("W", "B"),
        feed_matrix={water: [1.0, 0.0], isobutanol: [0.0, 1.0]},
        phases={"aqueous": "Liq", "organic": "Liq2"},
        identity_component="isobutanol",
        continuation=neutral.options["continuation"],
    )
    m.fs.state = m.fs.params.build_state_block([0], has_phase_equilibrium=True, defined_state=True)
    state = m.fs.state[0]
    state.flow_mol_comp["W"].fix(0.7)
    state.flow_mol_comp["B"].fix(0.3)
    state.temperature.fix(neutral.problem.T)
    state.pressure.fix(neutral.problem.P)
    assert degrees_of_freedom(m) == 0
    m.fs.state.initialize()
    _solve(m)
    assert pe.value(state.dens_mol_liq) > 0
    assert_units_consistent(m)
