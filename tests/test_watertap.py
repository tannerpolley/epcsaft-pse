"""Design v3 S4a: Engine activities on a WaterTAP 1.8.0 DSPM-DE nanofiltration unit."""

import json
import math
from pathlib import Path
from typing import Any

import epcsaft as engine
import pyomo.environ as p  # type: ignore[import-untyped]
import pytest
from engine_inputs import packet_root, raw_ln_activity
from epcsaft.parameters import parameter_document

pytest.importorskip("watertap")
from idaes.core import FlowsheetBlock  # type: ignore[import-untyped]
from idaes.core.util.model_statistics import degrees_of_freedom  # type: ignore[import-untyped]
from idaes.core.util.scaling import calculate_scaling_factors  # type: ignore[import-untyped]
from watertap.core.solvers import get_solver  # type: ignore[import-untyped]
from watertap.property_models.multicomp_aq_sol_prop_pack import (  # type: ignore[import-untyped]
    ActivityCoefficientModel,
    DensityCalculation,
    MCASParameterBlock,
)
from watertap.unit_models.nanofiltration_DSPMDE_0D import (  # type: ignore[import-untyped]
    NanofiltrationDSPMDE0D,
)

from epcsaft_pse import (
    ActivityReferenceError,
    check_activity_reference,
    refresh_activity_references,
)
from epcsaft_pse import _capabilities as caps
from epcsaft_pse.watertap import adapt_nanofiltration_dspmde

W, LI, NA, CL = "water", "lithium-cation", "sodium-cation", "chloride-anion"
MODEL = engine.Mixture(engine.Parameters.from_packets(packet_root(), [("held-2014-strategy2/1", (W, LI, NA, CL))]))
SPECIES = {"H2O": W, "Li_+": LI, "Na_+": NA, "Cl_-": CL}
IONS = ("Li_+", "Na_+", "Cl_-")
MW = {"H2O": MODEL.parameters.molar_masses[0], "Li_+": 0.006941, "Na_+": 0.02298977, "Cl_-": 0.035453}
SOLVER = get_solver()


def build_nf(T: float = 298.15) -> Any:
    """A 0.05 mol/kg LiCl + 0.3 mol/kg NaCl feed on a charged DSPM-DE membrane with Davies MCAS."""
    m = p.ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.properties = MCASParameterBlock(
        solute_list=list(IONS),
        diffusivity_data={("Liq", "Li_+"): 1.03e-9, ("Liq", "Na_+"): 1.33e-9, ("Liq", "Cl_-"): 2.03e-9},
        mw_data=MW,
        stokes_radius_data={"Li_+": 2.38e-10, "Na_+": 1.84e-10, "Cl_-": 1.21e-10},
        charge={"Li_+": 1, "Na_+": 1, "Cl_-": -1},
        activity_coefficient_model=ActivityCoefficientModel.davies,
        density_calculation=DensityCalculation.constant,
    )
    m.fs.unit = unit = NanofiltrationDSPMDE0D(property_package=m.fs.properties)
    for ion, flow in {"Li_+": 0.05, "Na_+": 0.3, "Cl_-": 0.35, "H2O": 1 / MW["H2O"]}.items():
        unit.inlet.flow_mol_phase_comp[0, "Liq", ion].fix(flow)  # mol/s per 1 kg/s water
    unit.inlet.temperature[0].fix(T)
    unit.inlet.pressure[0].fix(4e5)
    unit.radius_pore.fix(0.5e-9)
    unit.membrane_thickness_effective.fix(1.33e-6)
    unit.membrane_charge_density.fix(-27)
    unit.dielectric_constant_pore.fix(41.3)
    unit.mixed_permeate[0].pressure.fix(101325)
    unit.spacer_porosity.fix(0.85)
    unit.channel_height.fix(5e-4)
    unit.velocity[0, 0].fix(0.25)
    unit.area.fix(50)
    unit.spacer_mixing_efficiency.fix()
    unit.spacer_mixing_length.fix()
    for j, factor in (("H2O", 1e-1), *((ion, 1e1) for ion in IONS)):
        m.fs.properties.set_default_scaling("flow_mol_phase_comp", factor, index=("Liq", j))
    calculate_scaling_factors(m)
    return m


def solve(m: Any) -> None:
    m.fs.unit.initialize()  # the adapter's read-only check, then WaterTAP's own initialize
    result = SOLVER.solve(m)
    assert result.solver.termination_condition == p.TerminationCondition.optimal


def adapt(m: Any, **options: Any) -> Any:
    return adapt_nanofiltration_dspmde(m.fs.unit, model=MODEL, species=SPECIES, counter_ion="Cl_-", **options)


def adapted_states(unit: Any) -> list[Any]:
    fs = unit.feed_side
    return [
        *fs.properties_in.values(),
        *fs.properties_out.values(),
        *fs.properties_interface.values(),
        *unit.permeate_side.values(),
        *unit.mixed_permeate.values(),
    ]


def assert_engine_activity(unit: Any, rtol: float = 1e-10) -> None:
    """act_coeff·c equals the raw Engine activity at the fixed inlet temperature."""
    inlet = unit.feed_side.properties_in[0]
    T = p.value(inlet.temperature)
    for state in adapted_states(unit):
        moles = {SPECIES[k]: p.value(state.flow_mol_phase_comp["Liq", k]) for k in ("H2O", "Li_+", "Na_+")}
        moles[CL] = moles[LI] + moles[NA]  # the adapter's eliminated counter-ion
        interface = state.parent_component() is unit.feed_side.properties_interface
        P = p.value(inlet.pressure if interface else state.pressure)
        ln_a = raw_ln_activity(MODEL, T, P, moles)
        for ion in IONS:
            product = p.value(state.act_coeff_phase_comp["Liq", ion] * state.conc_mol_phase_comp["Liq", ion])
            assert product == pytest.approx(1000 * math.exp(ln_a[SPECIES[ion]]), rel=rtol, abs=0), (state.name, ion)


def partition_residual(unit: Any, side: str, t: Any, x: Any, j: str) -> float:
    """|activity ratio − steric·Born·Donnan| / (steric·Born·Donnan)."""
    row = getattr(unit, f"eq_interfacial_partitioning_{side}")[t, x, "Liq", j]
    donnan = getattr(unit, f"partition_factor_donnan_comp_{side}")[t, x, j]
    factors = p.value(unit.partition_factor_steric_comp[t, j] * unit.partition_factor_born_solvation_comp[t, j] * donnan)
    assert row.active
    return abs(p.value(row.body)) / factors


def temperature_flags(unit: Any) -> dict[str, bool]:
    return {v.name: v.fixed for v in unit.component_data_objects(p.Var, descend_into=True) if "temperature" in v.name}


def snapshot(m: Any) -> dict[str, Any]:
    return {v.name: v.value for v in m.component_data_objects(p.Var, descend_into=True)}


def structure(m: Any) -> tuple[Any, ...]:
    return (
        {c.name for c in m.component_data_objects(p.Constraint, active=True, descend_into=True)},
        {v.name: (v.lb, v.ub, v.fixed) for v in m.component_data_objects(p.Var, descend_into=True)},
        float(p.value(m.fs.properties.dielectric_constant)).hex(),
    )


def residuals(m: Any) -> dict[str, float]:
    return {
        c.name: p.value(c.body) for c in m.component_data_objects(p.Constraint, active=True, descend_into=True)
    }


@pytest.fixture(scope="module")
def adapted() -> tuple[Any, dict[str, Any]]:
    m = build_nf()
    unit = m.fs.unit
    before = {"dof": degrees_of_freedom(unit), "temperature": temperature_flags(unit)}
    adapt(m)
    solve(m)
    return m, before


def test_activity_rows_match_engine(adapted: tuple[Any, dict[str, Any]]) -> None:
    m, before = adapted
    unit = m.fs.unit
    assert degrees_of_freedom(unit) == before["dof"] == 0
    assert temperature_flags(unit) == before["temperature"]
    assert_engine_activity(unit)
    for state in adapted_states(unit):
        assert not any(row.active for row in state.eq_act_coeff_phase_comp.values())
        assert all(row.active for row in state.eq_act_coeff_epcsaft.values())


def test_partitions_and_pore_coefficients_stay_watertap(adapted: tuple[Any, dict[str, Any]]) -> None:
    unit = adapted[0].fs.unit
    for side in ("feed", "permeate"):
        assert max(partition_residual(unit, side, 0, x, j) for x in (0, 1) for j in IONS) <= 1e-8
    for pore in (*unit.pore_entrance.values(), *unit.pore_exit.values()):
        assert not hasattr(pore, "epcsaft_activity")
        rows = pore.eq_act_coeff_phase_comp
        assert all(row.active for row in rows.values())
        assert max(abs(p.value(row.body)) for row in rows.values()) <= 1e-8  # WaterTAP's Davies row


@pytest.mark.parametrize("location", ["pore_entrance", "pore_exit"])
def test_pore_locations_refused(location: str) -> None:
    m = build_nf()
    with pytest.raises(ValueError, match="pore states keep"):
        adapt(m, locations=("interface", location))


def test_unfixed_inlet_temperature_requires_live_reference() -> None:
    m = build_nf()
    m.fs.unit.inlet.temperature[0].unfix()
    if caps.ionic_reference_serializer() is not None:
        adapt(m)
        m.fs.unit.inlet.temperature[0].set_value(307.15)
        check_activity_reference(m)
        assert p.value(m.fs.unit.feed_side.properties_in[0].epcsaft_activity.activity_temperature) == 307.15
        return
    original = structure(m)
    with pytest.raises(ActivityReferenceError, match="fixed temperature"):
        adapt(m)
    assert structure(m) == original
    assert "initialize" not in m.fs.unit.__dict__


def test_changed_temperature_refreshes_only_frozen_reference() -> None:
    m = build_nf()
    unit = m.fs.unit
    adapt(m)
    solve(m)
    unit.inlet.temperature[0].fix(308.15)
    if caps.ionic_reference_serializer() is None:
        values = snapshot(m)
        with pytest.raises(ActivityReferenceError, match="refresh_activity_reference"):
            unit.initialize()
        assert snapshot(m) == values  # refused before any WaterTAP work
        refresh_activity_references(unit)
    assert p.value(unit.feed_side.properties_in[0].epcsaft_activity.activity_temperature) == 308.15
    solve(m)
    assert_engine_activity(unit)


def test_value_only_permittivity_guards_inlet_temperature() -> None:
    # Exercise the Archer-Wang water law on the same four-species adapter fixture.
    doc: Any = parameter_document(packet_root(), [("held-2014-strategy2/1", tuple(SPECIES.values()))])
    mea = json.loads((Path(__file__).parent / "data/mea/parameters.json").read_text())

    def water_law(data: Any) -> Any:
        return next(c for c in data["correlations"] if c["component_id"] == W and c["family"] == "relative_permittivity")

    law = water_law(mea)
    fields = ("form", "independent_variables", "constant", "reference_temperature", "terms", "correlation_id")
    water_law(doc).update({k: law[k] for k in fields})
    model = engine.Mixture(engine.Parameters.from_mapping(doc))
    m = build_nf()
    unit = m.fs.unit
    adapter = adapt_nanofiltration_dspmde(unit, model=model, species=SPECIES, counter_ion="Cl_-", permittivity=True)
    dielectric = m.fs.properties.dielectric_constant
    assert p.value(dielectric) == pytest.approx(78.4104, abs=5e-5)
    unit.inlet.temperature[0].fix(308.15)
    with pytest.raises(ActivityReferenceError, match="permittivity"):
        unit.initialize()
    assert p.value(dielectric) == pytest.approx(78.4104, abs=5e-5)
    refresh_activity_references(m)
    check_activity_reference(m)
    assert adapter.permittivity is not None and adapter.permittivity["temperature"] == 308.15
    assert p.value(dielectric) == pytest.approx(74.8736, abs=5e-5)
    unit.inlet.temperature[0].unfix()
    with pytest.raises(ActivityReferenceError, match="fixed inlet temperature"):
        check_activity_reference(m)
    adapter.detach()
    check_activity_reference(m)

    # Two-point flowsheet: every time point's inlet temperature must be fixed and consistent.
    m2 = p.ConcreteModel()
    m2.fs = FlowsheetBlock(dynamic=False, time_set=[0, 1])
    m2.fs.properties = MCASParameterBlock(
        solute_list=list(IONS),
        diffusivity_data={("Liq", "Li_+"): 1.03e-9, ("Liq", "Na_+"): 1.33e-9, ("Liq", "Cl_-"): 2.03e-9},
        mw_data=MW,
        stokes_radius_data={"Li_+": 2.38e-10, "Na_+": 1.84e-10, "Cl_-": 1.21e-10},
        charge={"Li_+": 1, "Na_+": 1, "Cl_-": -1},
        activity_coefficient_model=ActivityCoefficientModel.davies,
        density_calculation=DensityCalculation.constant,
    )
    m2.fs.unit = u2 = NanofiltrationDSPMDE0D(property_package=m2.fs.properties)
    for t in (0, 1):
        for ion, flow in {"Li_+": 0.05, "Na_+": 0.3, "Cl_-": 0.35, "H2O": 1 / MW["H2O"]}.items():
            u2.inlet.flow_mol_phase_comp[t, "Liq", ion].fix(flow)
        u2.inlet.temperature[t].fix(298.15)
        u2.inlet.pressure[t].fix(4e5)
    u2.radius_pore.fix(0.5e-9)
    u2.membrane_thickness_effective.fix(1.33e-6)
    u2.membrane_charge_density.fix(-27)
    u2.dielectric_constant_pore.fix(41.3)
    adapter2 = adapt_nanofiltration_dspmde(u2, model=model, species=SPECIES, counter_ion="Cl_-", permittivity=True)
    d2 = m2.fs.properties.dielectric_constant
    assert p.value(d2) == pytest.approx(78.4104, abs=5e-5)
    u2.inlet.temperature[1].fix(308.15)
    with pytest.raises(ActivityReferenceError, match="differ across time points"):
        check_activity_reference(m2)
    with pytest.raises(ActivityReferenceError, match="differ across time points"):
        refresh_activity_references(m2)
    assert p.value(d2) == pytest.approx(78.4104, abs=5e-5)
    u2.inlet.temperature[1].unfix()
    with pytest.raises(ActivityReferenceError, match="fixed inlet temperature"):
        check_activity_reference(m2)
    u2.inlet.temperature[0].fix(308.15)
    u2.inlet.temperature[1].fix(308.15)
    refresh_activity_references(m2)
    check_activity_reference(m2)
    assert p.value(d2) == pytest.approx(74.8736, abs=5e-5)
    adapter2.detach()


def test_permittivity_and_detach_restore_davies() -> None:
    baseline = build_nf()
    solve(baseline)
    S0 = snapshot(baseline)

    m = build_nf()
    unit = m.fs.unit
    original = structure(m)
    shared = build_nf()
    shared.fs.feed = shared.fs.properties.build_state_block([0], defined_state=True)
    with pytest.raises(ValueError, match="dedicated parameter block"):
        adapt(shared, permittivity=True)

    adapter = adapt(m, permittivity=True)

    def assert_engine_permittivity(T: float) -> None:
        point = adapter.audit()["permittivity"]
        assert point["temperature"] == T and point["original"] == 78.36
        expected = MODEL.state(T, P=point["pressure"], x=list(point["x"].values()), phase="liquid")
        assert p.value(m.fs.properties.dielectric_constant) == pytest.approx(
            expected.bulk_relative_permittivity, rel=1e-12, abs=0
        )

    assert_engine_permittivity(298.15)
    solve(m)
    assert_engine_activity(unit)
    unit.inlet.temperature[0].fix(308.15)
    refresh_activity_references(unit)  # also re-evaluates the permittivity at the new inlet point
    assert_engine_permittivity(308.15)

    adapter.detach()
    assert structure(m) == original
    assert "initialize" not in unit.__dict__
    # At the Davies solution, the detached model's rows equal the never-adapted model's bit for bit.
    for v in m.component_data_objects(p.Var, descend_into=True):
        v.set_value(S0[v.name], skip_validation=True)
    assert residuals(m) == residuals(baseline)
    solve(m)
    for name, value in snapshot(m).items():
        assert value == pytest.approx(S0[name], rel=1e-12, abs=1e-12 * max(1.0, abs(S0[name] or 0))), name
