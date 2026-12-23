"""Standard IDAES initialization (``default_initializer().initialize``) of the conserved package, on both targets.

``InitializerBase`` snapshots fixed and active flags, calls ``fix_initialization_states`` on the block, solves it and
restores the snapshot. Every case therefore compares the whole snapshot, not only the numbers.
"""

from typing import Any

import pyomo.environ as pe  # type: ignore[import-untyped]
import pytest
from carbonation_inputs import reference_solid_mol_kg
from idaes.core.initialization import InitializationStatus, InitializerBase  # type: ignore[import-untyped]
from idaes.core.util import scaling as iscale  # type: ignore[import-untyped]
from idaes.core.util.exceptions import ConfigurationError  # type: ignore[import-untyped]
from idaes.core.util.initialization import propagate_state  # type: ignore[import-untyped]
from idaes.core.util.model_statistics import degrees_of_freedom  # type: ignore[import-untyped]
from idaes.models.unit_models import Feed, Heater, Mixer, Product, Separator  # type: ignore[import-untyped]
from idaes.models.unit_models.mixer import MomentumMixingType  # type: ignore[import-untyped]
from pyomo.network import Arc  # type: ignore[import-untyped]
from released_units import FLASH, phase_flash
from test_candidate_solids import _params as candidate_flowsheet
from test_carbonation_sle import OUTLETS as SLE_OUTLETS
from test_carbonation_sle import T as SLE_T
from test_carbonation_sle import flowsheet as sle_flowsheet
from test_carbonation_sle import per_kg, solid
from test_carbonation_sle import solve as solve_tight
from test_conserved_energy import INVENTORIES as MEA_INVENTORIES
from test_conserved_energy import (
    R_Q0,
    direct_enthalpy,
    halite_vlse_options,
    mea_options,
)
from test_conserved_energy import feed as mea_feed
from test_conserved_properties import (
    FLASH_REF,
    OUTLETS,
    flowsheet,
    needs_phase_outlet_map,
    vlse,
)

from epcsaft_pse import SaturationBranchError, check_saturation_branch
from epcsaft_pse._capabilities import supports_candidate_solids, supports_phase_enthalpy
from epcsaft_pse.properties import ConservedEquilibriumStateData

T, P = 293.15, 5e5
FLASH_KINDS = [pytest.param("flash", marks=needs_phase_outlet_map), "routing"]
ESTIMATE = {"always_estimate_states": True}


def snapshot(block: Any) -> dict[str, Any]:
    """Fixed flags with their specified values, active flags and the selected saturation branches."""
    seen: dict[str, Any] = {
        v.name: (v.fixed, v.value if v.fixed else None)
        for b in block.values() for v in b.component_data_objects(pe.Var, descend_into=True)
    }
    for c in (c for b in block.values() for c in b.component_data_objects((pe.Block, pe.Constraint), descend_into=True)):
        seen[c.name] = c.active
        if isinstance(c, ConservedEquilibriumStateData) and c.config.has_phase_equilibrium:
            seen[f"{c.name} saturated"] = c.precipitating
            if c.params._guard:  # flags and branch must describe the same model
                (pair,) = (i for i in c._pairs if i[1] in c.params._solids)
                assert c.equilibrium.active == c.precipitating
                assert c.liquid_feed["water"].active != c.precipitating
                assert c.flow_mol_phase_comp_true[pair].fixed != c.precipitating
    return seen


def everything(state: Any) -> dict[str, Any]:
    """Every value and scaling factor, which IDAES does not restore. The inactive saturation index only mirrors a check."""
    return {
        v.name: (v.value, iscale.get_scaling_factor(v))
        for v in state.component_data_objects(pe.Var, active=True, descend_into=True)
    }


def initialize(block: Any, **config: Any) -> None:
    before = snapshot(block)
    assert block.default_initializer(**config).initialize(block) == InitializationStatus.Ok
    assert snapshot(block) == before


def refuses(block: Any, error: type[Exception], match: str) -> None:
    """The initializer raises and leaves every flag, specified value and branch as it was."""
    before = snapshot(block)
    with pytest.raises(error, match=match):
        block.default_initializer().initialize(block)
    assert snapshot(block) == before


def specify(port: Any, amounts: dict[str, float], temperature: float, *, fixed: bool = True) -> None:
    for k, n in amounts.items():
        port.flow_mol_comp[0, k].fix(n)
    port.temperature[0].set_value(temperature)
    port.pressure[0].set_value(P)
    if fixed:
        port.temperature.fix()
        port.pressure.fix()


def scaled(params: Any, factor: float) -> dict[str, float]:
    return {k: factor * n for k, n in params.anchor.items()}


# --- Units ------------------------------------------------------------------------------------


@pytest.mark.parametrize("fixed", [True, False], ids=["fixed_TP", "free_TP"])
@pytest.mark.parametrize("unit", [Feed, Product])
def test_feed_and_product(unit: Any, fixed: bool) -> None:
    m = flowsheet(**vlse(T, P))
    params = m.fs.params
    m.fs.unit = unit(property_package=params)
    specify(m.fs.unit.outlet if unit is Feed else m.fs.unit.inlet, scaled(params, 0.4), T + 7, fixed=fixed)
    initialize(m.fs.unit)
    state = m.fs.unit.properties[0]
    assert state.precipitating is False  # no equilibrium rows, so no branch
    assert state.temperature.value == T + 7 and state.pressure.value == P
    expected = 0.4 * sum(params.anchor.values()) * pe.value(state.enth_mol_phase["Liq"])
    assert pe.value(state.get_enthalpy_flow_terms("Liq")) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("fixed", [True, False], ids=["fixed_TP", "free_TP"])
def test_mixer(fixed: bool) -> None:
    m = flowsheet(**vlse(T, P))
    params = m.fs.params
    m.fs.unit = unit = Mixer(property_package=params, inlet_list=["a", "b"])
    specify(unit.a, scaled(params, 0.4), T, fixed=fixed)
    specify(unit.b, scaled(params, 0.3), T + 10, fixed=fixed)
    initialize(unit)
    for k, n in params.anchor.items():
        assert pe.value(unit.outlet.flow_mol_comp[0, k]) == pytest.approx(0.7 * n, rel=1e-8)
    assert pe.value(unit.outlet.temperature[0]) == pytest.approx(T + 10 * 3 / 7, rel=1e-8)
    assert pe.value(unit.outlet.pressure[0]) == pytest.approx(P, rel=1e-8)


@pytest.mark.parametrize("fixed", [True, False], ids=["fixed_TP", "free_TP"])
def test_heater(fixed: bool) -> None:
    m = flowsheet(**vlse(T, P))
    params = m.fs.params
    m.fs.unit = unit = Heater(property_package=params)
    specify(unit.inlet, scaled(params, 0.7), T, fixed=fixed)
    unit.outlet.temperature.fix(T + 10)
    initialize(unit)
    cp = 4.18 * pe.value(params.vol_mol_liq)  # J/(mol K)
    duty = 0.7 * sum(params.anchor.values()) * cp * 10
    assert pe.value(unit.heat_duty[0]) == pytest.approx(duty, rel=1e-8)


@pytest.mark.parametrize("fixed", [True, False], ids=["fixed_TP", "free_TP"])
def test_separator(fixed: bool) -> None:
    m = flowsheet(**vlse(T, P))
    params = m.fs.params
    m.fs.unit = unit = Separator(property_package=params, outlet_list=["x", "y"])
    specify(unit.inlet, scaled(params, 0.7), T + 7, fixed=fixed)
    unit.split_fraction[0, "x"].fix(0.3)
    initialize(unit)
    for port, share in ((unit.x, 0.21), (unit.y, 0.49)):
        for k, n in params.anchor.items():
            assert pe.value(port.flow_mol_comp[0, k]) == pytest.approx(share * n, rel=1e-8)
        assert pe.value(port.temperature[0]) == pytest.approx(T + 7, rel=1e-8)


@pytest.mark.parametrize("fixed", [True, False], ids=["fixed_TP", "free_TP"])
@pytest.mark.parametrize("kind", FLASH_KINDS)
def test_phase_routing_unit(kind: str, fixed: bool) -> None:
    ref = FLASH_REF["native_flash_test_point"]
    m = flowsheet(**vlse(T, P))
    m.fs.unit = unit = phase_flash(kind, m.fs.params, OUTLETS)
    specify(unit.inlet, ref["inlet_flow_mol_comp"], ref["T_K"], fixed=fixed)
    unit.control_volume.properties_out[0].temperature.fix(ref["T_K"])
    initialize(unit)
    for phase, port in OUTLETS.items():
        for k in m.fs.params.component_list:
            expected = ref["flow_mol_phase_comp"][f"{phase}|{k}"]
            assert pe.value(getattr(unit, port).flow_mol_comp[0, k]) == pytest.approx(
                expected, rel=1e-6, abs=1e-8 * ref["feed_total"]
            ), (port, k)


@pytest.mark.parametrize("enthalpy", ["system", "phase"])
def test_heater_on_the_engine_enthalpy_modes(enthalpy: str) -> None:
    if enthalpy == "phase" and not supports_phase_enthalpy():
        with pytest.raises(AttributeError, match="requires Engine v10"):
            flowsheet(**mea_options() | {"enthalpy": enthalpy})
        return
    m = flowsheet(**mea_options() | {"enthalpy": enthalpy})
    m.fs.unit = unit = Heater(property_package=m.fs.params, has_phase_equilibrium=True)
    mea_feed(unit.inlet, R_Q0[0])
    unit.outlet.temperature.fix(353.65)
    initialize(unit)
    expected = direct_enthalpy(353.65) - direct_enthalpy(R_Q0[0])
    assert pe.value(unit.heat_duty[0]) == pytest.approx(expected, rel=1e-6)
    outlet = unit.control_volume.properties_out[0]
    for k in MEA_INVENTORIES:
        total = sum(pe.value(outlet.flow_mol_phase_comp[p, k]) for p in ("Liq", "Vap"))
        assert total == pytest.approx(unit.inlet.flow_mol_comp[0, k].value, rel=1e-8)


@pytest.mark.xfail(
    not FLASH and supports_phase_enthalpy(), strict=True, raises=ValueError,
    reason="IDAES 2.13.0 Flash has no phase_outlet_map",
)
def test_flash_with_phase_enthalpies_away_from_the_anchor() -> None:
    """IDAES keeps outlet values that exist, here the anchor. ``always_estimate_states`` starts from the inlet."""
    if not supports_phase_enthalpy():
        with pytest.raises(AttributeError, match="requires Engine v10"):
            flowsheet(**halite_vlse_options())
        return
    from idaes.models.unit_models import Flash  # type: ignore[import-untyped]

    m = flowsheet(**halite_vlse_options())
    m.fs.unit = unit = Flash(property_package=m.fs.params, ideal_separation=True, phase_outlet_map=OUTLETS)
    for k, n in scaled(m.fs.params, 0.7).items():
        unit.inlet.flow_mol_comp[0, k].fix(n)
    unit.inlet.temperature.fix(325)
    unit.inlet.pressure.fix(2e5)
    unit.heat_duty.fix(1000)
    unit.deltaP.fix(0)
    initialize(unit, **ESTIMATE)
    cv = unit.control_volume
    h_in, h_out = (sum(pe.value(s[0].enth_flow_phase[p]) for p in OUTLETS) for s in (cv.properties_in, cv.properties_out))
    assert h_out - h_in == pytest.approx(1000, abs=1e-8 * abs(h_in))
    assert 325 < cv.properties_out[0].temperature.value < 326


# --- State blocks -----------------------------------------------------------------------------


def test_indexed_state_block_reproduces_the_record() -> None:
    cases = [FLASH_REF["native_flash_test_point"], FLASH_REF["bicarbonation"]]
    m = flowsheet(**vlse(T, P))
    m.fs.states = m.fs.params.build_state_block([0, 1], has_phase_equilibrium=True, defined_state=True)
    for i, ref in enumerate(cases):
        for k, n in ref["inlet_flow_mol_comp"].items():
            m.fs.states[i].flow_mol_comp[k].fix(n)
        m.fs.states[i].temperature.set_value(ref["T_K"])
        m.fs.states[i].pressure.set_value(ref["P_Pa"])
    m.fs.states[0].temperature.fix()  # index 1 keeps a free temperature and pressure
    initialize(m.fs.states)
    for i, ref in enumerate(cases):
        for key, expected in ref["flow_mol_phase_comp_true"].items():
            assert pe.value(m.fs.states[i].flow_mol_phase_comp_true[tuple(key.split("|"))]) == pytest.approx(
                expected, rel=1e-6, abs=1e-8 * ref["feed_total"]
            ), (i, key)


def test_scalar_state_block() -> None:
    m = sle_flowsheet()
    m.fs.state = state = m.fs.params.build_state_block(has_phase_equilibrium=True, defined_state=True)
    for e, n in per_kg(3.0, 1.30, 1.15).items():
        state.flow_mol_comp[e].fix(n)
    initialize(state)
    assert solid(state) == pytest.approx(reference_solid_mol_kg(3.0, li=1.30, c=1.15), rel=1e-6)


def test_candidate_solids_need_no_branch() -> None:
    if not supports_candidate_solids():
        with pytest.raises(ValueError, match="requires Engine v10"):
            candidate_flowsheet()
        return
    m = candidate_flowsheet()
    m.fs.states = m.fs.params.build_state_block([0, 1], has_phase_equilibrium=True, defined_state=True)
    for i, na in enumerate((1, 8)):
        m.fs.states[i].flow_mol_comp["Na"].fix(na)
        m.fs.states[i].flow_mol_comp["Cl"].fix(na + 1)
    initialize(m.fs.states)
    halite = [m.fs.states[i].flow_mol_phase_comp_true["Sol", "halite"].value for i in (0, 1)]
    assert halite[0] == pytest.approx(0, abs=1e-10) and halite[1] > 1
    check_saturation_branch(m)


# --- Connected flowsheet ----------------------------------------------------------------------

STREAMS = {"feed1": ["s1"], "feed2": ["s2"], "mixer": ["s3"], "heater": ["s4"], "split": ["s5", "s6"],
           "flash": ["s7"], "vent": [], "liquor": []}


def connected() -> Any:
    """Two feeds, mixer, heater and split, with one branch flashed to a liquid product."""
    m = flowsheet(**vlse(T, P))
    fs, params = m.fs, m.fs.params
    fs.feed1, fs.feed2 = Feed(property_package=params), Feed(property_package=params)
    fs.mixer = Mixer(property_package=params, inlet_list=["a", "b"], momentum_mixing_type=MomentumMixingType.none)
    fs.heater = Heater(property_package=params)
    fs.split = Separator(property_package=params, outlet_list=["x", "y"])
    fs.flash = phase_flash("routing", params, OUTLETS)
    fs.vent, fs.liquor = Product(property_package=params), Product(property_package=params)
    for name, source, destination in (
        ("s1", fs.feed1.outlet, fs.mixer.a), ("s2", fs.feed2.outlet, fs.mixer.b),
        ("s3", fs.mixer.outlet, fs.heater.inlet), ("s4", fs.heater.outlet, fs.split.inlet),
        ("s5", fs.split.x, fs.vent.inlet), ("s6", fs.split.y, fs.flash.inlet),
        ("s7", fs.flash.liq_outlet, fs.liquor.inlet),
    ):
        fs.add_component(name, Arc(source=source, destination=destination))
    pe.TransformationFactory("network.expand_arcs").apply_to(m)
    specify(fs.feed1.outlet, scaled(params, 0.4), T)
    specify(fs.feed2.outlet, scaled(params, 0.6), T)
    fs.mixer.outlet.pressure.fix(P)
    fs.heater.outlet.temperature.fix(T + 0.5)
    fs.split.split_fraction[0, "x"].fix(0.3)
    fs.flash.control_volume.properties_out[0].temperature.fix(T)
    assert degrees_of_freedom(m) == 0
    return m


def test_connected_flowsheet_matches_the_legacy_initialized_solve() -> None:
    solved = {}
    for route in ("standard", "legacy"):
        m = connected()
        for name, arcs in STREAMS.items():
            unit = m.fs.component(name)
            initialize(unit) if route == "standard" else unit.initialize()
            for arc in arcs:
                propagate_state(m.fs.component(arc))
        assert degrees_of_freedom(m) == 0
        solve_tight(m)
        solved[route] = m
    fs, params = solved["standard"].fs, solved["standard"].fs.params
    n_total = sum(params.anchor.values())
    for k, n in params.anchor.items():
        out = [fs.vent.inlet, *(getattr(fs.flash, port) for port in OUTLETS.values())]
        assert sum(pe.value(port.flow_mol_comp[0, k]) for port in out) == pytest.approx(n, rel=1e-9)
    duty = pe.value(fs.heater.heat_duty[0])
    assert duty == pytest.approx(n_total * 4.18 * pe.value(params.vol_mol_liq) * 0.5, rel=1e-9)
    assert pe.value(fs.flash.sol_outlet.flow_mol_comp[0, "lithium"]) > 1
    legacy = {v.name: v.value for v in solved["legacy"].component_data_objects(pe.Var)}
    for v in solved["standard"].component_data_objects(pe.Var):
        assert v.value == pytest.approx(legacy[v.name], rel=1e-8, abs=1e-10 * n_total), v.name


# --- Saturation branch ------------------------------------------------------------------------


def carbonation(li: float, kind: str = "routing", nacl: float = 3.0) -> tuple[Any, Any, dict[str, float]]:
    m = sle_flowsheet()
    m.fs.unit = unit = phase_flash(kind, m.fs.params, SLE_OUTLETS, isothermal=True)
    feed = per_kg(nacl, li, 1.15, 10.0)
    for e, n in feed.items():
        unit.inlet.flow_mol_comp[0, e].fix(n)
    return m, unit, feed


@pytest.mark.parametrize("kind", FLASH_KINDS)
def test_fresh_saturated_unit(kind: str) -> None:
    m, unit, _ = carbonation(1.30, kind)
    assert not isinstance(unit.control_volume.properties_in[0].temperature, pe.Var)  # fixed by the package
    assert pe.value(unit.control_volume.properties_in[0].temperature) == SLE_T
    initialize(unit)
    state = unit.control_volume.properties_out[0]
    assert state.precipitating
    assert solid(state) == pytest.approx(10 * reference_solid_mol_kg(3.0, li=1.30, c=1.15), rel=1e-6)
    solve_tight(m)
    check_saturation_branch(m)


def test_undersaturated_unit_needs_the_branch_chosen_first() -> None:
    m, unit, feed = carbonation(0.10)
    refuses(unit, SaturationBranchError, r"needs the undersaturated branch.*own initialize\(\)")
    assert unit.control_volume.properties_in[0].precipitating
    unit.initialize()
    assert not unit.control_volume.properties_out[0].precipitating
    initialize(unit)
    for s in (unit.control_volume.properties_in[0], unit.control_volume.properties_out[0]):
        assert not s.precipitating and solid(s) == 0
    solve_tight(m)
    check_saturation_branch(m)
    for e, n in feed.items():
        assert pe.value(unit.liq_outlet.flow_mol_comp[0, e]) == pytest.approx(n, rel=1e-8)
    # A feed moved back across saturation is refused on the undersaturated branch.
    for e, n in per_kg(3.0, 1.30, 1.15, 10.0).items():
        unit.inlet.flow_mol_comp[0, e].fix(n)
    refuses(unit, SaturationBranchError, "needs the saturated branch")


def test_restored_flags_cannot_contradict_the_branch() -> None:
    """A custom initializer may run the legacy initialize(). Its restore then puts the saturated rows back."""
    m, unit, _ = carbonation(0.10)
    before = snapshot(unit)
    restorer = InitializerBase()
    restorer.get_current_state(unit)
    unit.initialize()
    restorer.restore_model_state(unit)
    assert snapshot(unit) == before
    with pytest.raises(SaturationBranchError, match="contradicts the saturated branch"):
        check_saturation_branch(m)


def test_hook_failure_on_a_later_index_restores_every_state() -> None:
    m = sle_flowsheet()
    m.fs.states = states = m.fs.params.build_state_block([0, 1], has_phase_equilibrium=True, defined_state=True)
    for i, li in enumerate((1.30, 0.10)):
        for e, n in per_kg(3.0, li, 1.15).items():
            states[i].flow_mol_comp[e].set_value(n)
    before = snapshot(states), everything(states[0])
    refuses(states, SaturationBranchError, r"states\[1\].*needs the undersaturated branch")
    with pytest.raises(SaturationBranchError):
        states.fix_initialization_states()  # a direct caller has no initializer to restore the flags
    assert (snapshot(states), everything(states[0])) == before
    states[1].flow_mol_comp["Li"].set_value(None)
    with pytest.raises(ConfigurationError, match="does not have a value"):
        states.fix_initialization_states()
    assert (snapshot(states), everything(states[0])) == before
    # The legacy route may switch branches, so a bad index must not leave an earlier one switched.
    for i, li in enumerate((0.10, 1.30)):
        for e, n in per_kg(3.0, li, 1.15).items():
            states[i].flow_mol_comp[e].set_value(n)
    states[1].flow_mol_comp["Na"].set_value(1.0)
    before = snapshot(states), everything(states[0])
    with pytest.raises(ValueError, match=r"states\[1\].*never projected"):
        states.initialize()
    assert (snapshot(states), everything(states[0])) == before


# --- Refusals ---------------------------------------------------------------------------------


def test_refused_feeds_restore_the_model() -> None:
    _m, unit, feed = carbonation(1.30)  # keep the model: a block holds only a weak reference to its parent
    unit.inlet.flow_mol_comp[0, "Na"].fix(feed["Na"] * (1 + 1e-6))
    refuses(unit, ValueError, "never projected")
    _m, unit, _ = carbonation(1.30, nacl=6.5)
    refuses(unit, ValueError, "outside the carbonation domain")


# --- Legacy interface -------------------------------------------------------------------------


def test_legacy_hold_and_release_are_unchanged() -> None:
    m = sle_flowsheet()
    m.fs.states = states = m.fs.params.build_state_block([0], has_phase_equilibrium=True, defined_state=True)
    state = states[0]
    feed = per_kg(3.0, 0.10, 1.15)
    state.flow_mol_comp["Li"].fix(feed["Li"])
    flags = states.initialize(state_args={"flow_mol_comp": feed}, hold_state=True)
    assert flags == {(0, "flow_mol_comp", e): e == "Li" for e in feed}
    assert all(state.flow_mol_comp[e].fixed and state.flow_mol_comp[e].value == n for e, n in feed.items())
    assert not state.precipitating
    states.release_state(flags)
    assert [e for e in feed if state.flow_mol_comp[e].fixed] == ["Li"]
    assert not state.precipitating and solid(state) == 0
    assert states.initialize() is None
    assert [e for e in feed if state.flow_mol_comp[e].fixed] == ["Li"]
