"""Common-reference VL halite wiring case, outside the packet calibration domain."""

from dataclasses import replace
from typing import Any

import pyomo.environ as p  # type: ignore[import-untyped]
import pytest
from epcsaft import equilibrium as eq
from idaes.core import FlowsheetBlock, MaterialFlowBasis  # type: ignore[import-untyped]
from idaes.core.util import scaling as iscale  # type: ignore[import-untyped]
from idaes.models.unit_models import MSContactor  # type: ignore[import-untyped]
from test_conserved_energy import CL, CO2, NA, WATER, halite_vlse_options
from test_mscontactor_flows import (
    ION_MASSES,
    FluidStreamParameters,
    _assert_square_full_rank,
    _solve_coupled,
)
from test_mscontactor_solids import _snapshot

from epcsaft_pse import adapt_mscontactor, check_solid_branches
from epcsaft_pse._capabilities import supports_phase_enthalpy


def case(salt: float = 8, count: int = 1, mass: bool = False) -> tuple[Any, dict[str, Any]]:
    opts = halite_vlse_options()
    model, problem = opts["model"], opts["problem"]
    m = p.ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    streams = {}
    for stream, phase in zip(("liquid", "gas"), problem.phases, strict=True):
        params = FluidStreamParameters(
            phase=opts["phases"][phase.name],
            phase_kind=phase.kind,
            components=phase.support,
            flow_basis=MaterialFlowBasis.mass if mass else MaterialFlowBasis.molar,
        )
        m.fs.add_component(stream + "_params", params)
        streams[stream] = {
            "property_package": params,
            "has_energy_balance": False,
            "has_pressure_balance": stream == "liquid",
        }
    m.fs.unit = unit = MSContactor(number_of_finite_elements=count, streams=streams)
    mw = dict(zip(model.component_ids, model.parameters.molar_masses, strict=True))
    mw.update(ION_MASSES)
    for stream, feeds in (
        ("liquid", {WATER: 55.5, NA: salt, CL: salt}),
        ("gas", {CO2: 1.0}),
    ):
        inlet = getattr(unit, stream + "_inlet_state")[0]
        inlet.temperature.fix(problem.T)
        inlet.pressure.fix(problem.P)
        for j in inlet.component_list:
            inlet.flow[j].fix(feeds.get(j, 0) * (mw[j] if mass else 1))
            if count > 1:
                getattr(unit, stream)[0, 1].flow[j].set_value(inlet.flow[j].value)
    return m, {
        "model": model,
        "problem": problem,
        "temperature": problem.T,
        "identity_component": WATER,
        "engine_phases": {"liquid": "L", "gas": "V"},
        "counter_ion": CL,
        "energy": True,
        "molar_masses": mw if mass else None,
    }


def verify(m: Any, cfg: dict[str, Any], adapter: Any) -> None:
    _solve_coupled(m)
    rank = _assert_square_full_rank(m)
    check_solid_branches(m)
    unit = m.fs.unit
    audit = adapter.audit()
    for (t, e), stage in adapter.stages.items():
        report = audit[t, e]
        assert report["charge"]["status"] == report["solid"]["status"] == "passed"
        assert report["cold"]["status"] == report["enthalpy"]["status"] == "same", report
        assert all(v["status"] == "same" for v in report["conserved_outlets"].values())
        n = sum(p.value(x) for x in stage.solid_removal.values())
        h = sum(p.value(x) for x in stage.solid_enthalpy.values())
        incoming = p.value(stage.solid_inflow["halite"])
        feed = {}
        for j in cfg["model"].component_ids:
            divisor = (cfg["molar_masses"] or {}).get(j, 1)
            streams = ("liquid", "gas") if j in (WATER, CO2) else ("liquid",)
            upstream = [getattr(unit, s + "_inlet_state")[t] if e == 1 else getattr(unit, s)[t, e - 1] for s in streams]
            feed[j] = sum(st.flow[j].value for st in upstream) / divisor + (incoming if j in (NA, CL) else 0)
            outlet = sum(getattr(unit, s)[t, e].flow[j].value for s in streams) / divisor
            assert outlet + (n if j in (NA, CL) else 0) == pytest.approx(feed[j], rel=1e-12)
        temp = unit.liquid[t, e].temperature.value
        native = eq.solve_equilibrium(cfg["model"], replace(cfg["problem"], T=temp, feed=eq.Amounts(feed)))
        assert native.success, native.message
        assert n == pytest.approx(native.solid_amounts[0], rel=1e-10, abs=1e-12)
        direct = eq.derivative(cfg["model"], native, ("SolidEnthalpy", 0), "temperature_k")
        assert direct.value is not None
        assert h == pytest.approx(direct.value, rel=1e-10, abs=1e-9)
        if e == 1:
            fluid = p.value(stage.liquid_inlet_enthalpy.enthalpy) + p.value(
                stage.gas_inlet_enthalpy.outputs["molar_enthalpy", None]
            )
        else:
            fluid = sum(p.value(x) for x in adapter.stages[t, e - 1].phase_enthalpy.values())
        residual = fluid + p.value(stage.solid_inlet_enthalpy) + stage.heat_duty.value - stage.system_enthalpy.value
        assert abs(residual) < 1e-6
        print(
            "VLSE",
            rank,
            e,
            temp,
            stage.heat_duty.value,
            n,
            h,
            h - direct.value,
            residual,
        )


@pytest.mark.parametrize("candidate", [False, True])
@pytest.mark.parametrize("salt", [8, 3])
def test_stage(candidate: bool, salt: float) -> None:
    m, cfg = case(salt)
    unit = m.fs.unit
    if not supports_phase_enthalpy():
        with pytest.raises(ValueError, match="qualified solid calorics"):
            adapt_mscontactor(unit, **cfg)
        return
    adapter = adapt_mscontactor(unit, **cfg, candidate_solids=candidate)
    stage = adapter.stages[0, 1]
    verify(m, cfg, adapter)
    assert (sum(stage.solid_removal.get_values().values()) > 1e-10) == (salt == 8)
    if salt == 3 and not candidate:
        assert stage.solid_enthalpy.fixed and stage.solid_enthalpy.value == 0
        assert ("solid_enthalpy", "halite") not in stage.equilibrium.outputs
    unit.liquid[0, 1].temperature.fix(325)
    stage.heat_duty.unfix()
    stage.equilibrium.reanchor()
    verify(m, cfg, adapter)
    assert abs(stage.heat_duty.value) > 1


@pytest.mark.parametrize("salt", [8, 3])
def test_feed(salt: float) -> None:
    m, cfg = case(salt, mass=True)
    incoming = {(0, 1, "halite"): {"flow": 0.5, "temperature": 320}}
    if not supports_phase_enthalpy():
        with pytest.raises(ValueError, match="qualified solid calorics"):
            adapt_mscontactor(m.fs.unit, **cfg, incoming_solids=incoming)
        return
    adapter = adapt_mscontactor(m.fs.unit, **cfg, incoming_solids=incoming)
    verify(m, cfg, adapter)
    stage = adapter.stages[0, 1]
    assert (stage.solid_removal.value > 0.5) == (salt == 8)
    result = eq.solve_equilibrium(cfg["model"], replace(cfg["problem"], T=320))
    solid = eq.derivative(cfg["model"], result, ("SolidEnthalpy", 0), "temperature_k")
    assert solid.value is not None
    assert p.value(stage.solid_inlet_enthalpy) == pytest.approx(0.5 * solid.value / result.solid_amounts[0], rel=1e-12)


def test_transfer() -> None:
    m, cfg = case(count=2)
    m.n = p.Var(units=p.units.mol / p.units.s, initialize=0.5, bounds=(0, None))
    m.h = p.Var(units=p.units.W, initialize=-2e5)
    incoming = {(0, 2, "halite"): {"flow": m.n, "enthalpy": m.h}}
    if not supports_phase_enthalpy():
        with pytest.raises(ValueError, match="qualified solid calorics"):
            adapt_mscontactor(m.fs.unit, **cfg, incoming_solids=incoming)
        return
    adapter = adapt_mscontactor(m.fs.unit, **cfg, candidate_solids=True, incoming_solids=incoming)
    first, last = adapter.stages.values()
    m.transfer = p.Constraint(expr=m.n == 0.5 * first.solid_removal["halite"])
    m.energy = p.Constraint(expr=m.h == 0.5 * first.solid_enthalpy["halite"])
    iscale.set_scaling_factor(m.h, 1 / abs(m.h.value))
    iscale.constraint_scaling_transform(m.energy, 1 / abs(m.h.value))
    verify(m, cfg, adapter)
    exported = first.solid_removal["halite"].value * 0.5 + last.solid_removal["halite"].value
    assert exported + m.fs.unit.liquid[0, 2].flow[NA].value == pytest.approx(8, rel=1e-12)
    assert (
        abs(first.system_enthalpy.value - first.solid_enthalpy["halite"].value * 0.5 - last.system_enthalpy.value)
        < 1e-6
    )


def test_admission() -> None:
    m, cfg = case()
    unit = m.fs.unit
    before = _snapshot(unit)
    problem = cfg["problem"]
    missing = replace(problem, solids=[replace(problem.solids[0], calorics=())])
    with pytest.raises(ValueError, match="qualified solid calorics"):
        adapt_mscontactor(unit, **(cfg | {"problem": missing}))
    for name, spec in (
        ("other", {"flow": 1}),
        ("halite", {"flow": -1, "enthalpy": 0}),
        ("halite", {"flow": float("nan"), "enthalpy": 0}),
        ("halite", {"flow": 1}),
        ("halite", {"flow": 1, "temperature": -10}),
        ("halite", {"flow": 1, "enthalpy": float("inf")}),
    ):
        with pytest.raises(ValueError, match="solid"):
            adapt_mscontactor(unit, **cfg, incoming_solids={(0, 1, name): spec})
    assert _snapshot(unit) == before


def test_candidate_switch_on_temperature_change() -> None:
    m, cfg = case(6.9)
    if not supports_phase_enthalpy():
        with pytest.raises(ValueError, match="qualified solid calorics"):
            adapt_mscontactor(m.fs.unit, **cfg)
        return
    adapter = adapt_mscontactor(m.fs.unit, **cfg, candidate_solids=True)
    stage = adapter.stages[0, 1]
    stage.heat_duty.unfix()
    for temperature, present in ((320, True), (330, False)):
        m.fs.unit.liquid[0, 1].temperature.fix(temperature)
        verify(m, cfg, adapter)
        assert (stage.solid_removal["halite"].value > 1e-10) == present
    stage.solid_enthalpy["halite"].set_value(1)
    assert ("solid_enthalpy", "halite") in adapter.audit()[0, 1]["cold"]["differences"]


def test_isothermal_incoming_solid() -> None:
    m, cfg = case(3)
    cfg["energy"] = False
    unit = m.fs.unit
    adapter = adapt_mscontactor(unit, **cfg, incoming_solids={(0, 1, "halite"): {"flow": 0.5}})
    _solve_coupled(m)
    _assert_square_full_rank(m)
    assert adapter.stages[0, 1].solid_removal.value == 0
    for ion in (NA, CL):
        assert unit.liquid[0, 1].flow[ion].value == pytest.approx(3.5, rel=1e-12)
    assert adapter.audit()[0, 1]["solid"]["status"] == "passed"
