"""P14 parity on one installed pair, with cases and tolerances from issue #48.

VL covers the declared vapor-liquid topology. LL checks numerical closure.
"""

import math
from dataclasses import replace
from typing import Any

import epcsaft as engine
import pyomo.environ as p  # type: ignore[import-untyped]
import pytest
from engine_inputs import packet_root
from epcsaft import DensityBranch, _core
from epcsaft import equilibrium as eq
from epcsaft.idaes import check_state
from idaes.core import FlowsheetBlock  # type: ignore[import-untyped]
from idaes.core.util.model_statistics import degrees_of_freedom  # type: ignore[import-untyped]
from idaes.models.properties.modular_properties.base.generic_property import (  # type: ignore[import-untyped]
    GenericParameterBlock,
)
from idaes.models.unit_models import Compressor, Turbine  # type: ignore[import-untyped]
from idaes.models.unit_models.pressure_changer import (  # type: ignore[import-untyped]
    ThermodynamicAssumption,
)
from pyomo.util.check_units import assert_units_consistent  # type: ignore[import-untyped]
from test_mscontactor_reactive_ll import AQ, ORG, _inlet, _native
from test_mscontactor_reactive_ll import _build as _build_ll
from test_mscontactor_reactive_vl import (
    _build_single_stage_mea,
    _direct_system_enthalpy,
    _solve_energy,
)

from epcsaft_pse import generic_property_configuration, get_coupled_cyipopt_solver
from epcsaft_pse._capabilities import supports_phase_enthalpy
from epcsaft_pse.examples.reactive_ll import reactive_ll

FLOW = 2.0  # mol/s
NASA9 = "nasa-glenn-2002-ideal-gas/1/parameters/nasa9-records.json"


def _ethane(calorics: bool) -> engine.Pure:
    parameters = engine.Parameters.from_packets(packet_root(), [("gross-2001-methane-ethane/3", ("ethane",))])
    if not calorics:
        return engine.Pure(parameters)
    packet = engine.ThermochemistryPacket(engine.installed_packet_root() / NASA9)
    return engine.Pure(parameters, thermochemistry=packet.select(["ethane"]))


def _pressure_changer(model: engine.Pure, compress: bool, eta: float) -> tuple[Any, float, float, float]:
    t_in, p_in, p_out = (270.0, 1e5, 1.4e5) if compress else (290.0, 1.4e5, 1e5)
    m = p.ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.props = GenericParameterBlock(
        **generic_property_configuration(
            model,
            phases=("vapor",),
            temperature_ref=298.15,
            pressure_ref=1e5,
            state_bounds={
                "flow_mol_comp": (0, FLOW, 10),
                "temperature": (200, t_in, 305),
                "pressure": (5e4, 1e5, 1e6),
            },
        )
    )
    m.fs.unit = unit = (Compressor if compress else Turbine)(
        property_package=m.fs.props, thermodynamic_assumption=ThermodynamicAssumption.isentropic
    )
    unit.inlet.flow_mol_comp[0, "ethane"].fix(FLOW)
    unit.inlet.temperature.fix(t_in)
    unit.inlet.pressure.fix(p_in)
    unit.outlet.pressure.fix(p_out)
    unit.efficiency_isentropic.fix(eta)
    return m, t_in, p_in, p_out


@pytest.mark.parametrize("eta", [1.0, 0.8])
@pytest.mark.parametrize("compress", [True, False], ids=["compressor", "turbine"])
def test_pressure_changer_matches_native_ps_and_ph(compress: bool, eta: float) -> None:
    if not hasattr(_core, "caloric_asl_rows"):
        assert engine.__version__ == "0.2.2"
        with pytest.raises(NotImplementedError, match="has not implemented a method for entr_mol_phase"):
            _pressure_changer(_ethane(False), compress, eta)
        return
    model = _ethane(True)
    m, t_in, p_in, p_out = _pressure_changer(model, compress, eta)
    assert degrees_of_freedom(m) == 0
    assert_units_consistent(m)
    result = get_coupled_cyipopt_solver(m, linear_solver="mumps", limited_memory=False, tol=1e-12).solve(m)
    assert result.solver.termination_condition == p.TerminationCondition.optimal, result.solver

    unit = m.fs.unit
    inlet, ideal, actual = (
        unit.control_volume.properties_in[0],
        unit.properties_isentropic[0],
        unit.control_volume.properties_out[0],
    )
    for block in (inlet, ideal, actual):
        assert check_state(block, "vapor").diagnostics.returned_branch == DensityBranch.Vapor
        saturation = eq.solve_equilibrium(model, model.saturation(p.value(block.temperature)))
        assert saturation.success and saturation.pressure is not None
        assert p.value(block.pressure) < saturation.pressure

    start = model.state(t_in, P=p_in, phase="vapor")
    s_in, h_in = start.total_entropy, start.total_enthalpy
    assert s_in is not None and h_in is not None

    def flash(
        *, entropy_j_per_k: float | None = None, enthalpy_j: float | None = None
    ) -> tuple[float, float]:
        state = eq.solve_equilibrium(
            model,
            eq.Problem(
                T=eq.Free(t_in),
                P=p_out,
                feed=eq.Amounts({"ethane": 1.0}),
                phases=[eq.Phase("V", kind="vapor")],
                row_tolerance=1e-11,
                entropy_j_per_k=entropy_j_per_k,
                enthalpy_j=enthalpy_j,
            ),
        )
        assert state.success and state.requested_tolerance_met and state.temperature is not None, (
            state.message
        )
        enthalpy = model.state(state.temperature, P=p_out, phase="vapor").total_enthalpy
        assert enthalpy is not None
        return state.temperature, enthalpy

    t_ps, h_ps = flash(entropy_j_per_k=s_in)
    dh = (h_ps - h_in) * (1 / eta if compress else eta)
    t_ph, h_ph = flash(enthalpy_j=h_in + dh)
    work = p.value(unit.work_mechanical[0])
    generated = p.value(actual.entr_mol) - p.value(inlet.entr_mol)
    print(f"T_ps {t_ps} T_ph {t_ph} W {work} s_gen {generated}")
    assert p.value(unit.outlet.flow_mol_comp[0, "ethane"]) == pytest.approx(FLOW, rel=1e-10)
    assert p.value(ideal.temperature) == pytest.approx(t_ps, rel=1e-8)
    assert p.value(inlet.entr_mol) == pytest.approx(s_in, rel=1e-8)
    assert p.value(ideal.entr_mol) == pytest.approx(s_in, rel=1e-8)
    assert p.value(actual.temperature) == pytest.approx(t_ph, rel=1e-8)
    assert p.value(actual.enth_mol) == pytest.approx(h_ph, rel=1e-8)
    assert work * (1 if compress else -1) > 0
    assert work == pytest.approx(FLOW * dh, rel=1e-8)
    assert abs(work - FLOW * (p.value(actual.enth_mol) - p.value(inlet.enth_mol))) <= 1e-8 * abs(work)
    if eta == 1:
        assert abs(generated) <= 1e-8 * abs(s_in)
    else:
        assert generated > 1e-8 * abs(s_in)


def test_reactive_vl_stage_matches_native_ph() -> None:
    model, problem, m, adapter, _, _, _, hl, hv = _build_single_stage_mea()
    h_in = math.fsum([hl, hv])
    ph = replace(problem, T=eq.Free(350.15), enthalpy_j=h_in)
    direct = eq.solve_equilibrium(model, ph)
    assert direct.success and direct.phase_count == 2 and direct.temperature is not None
    _solve_energy(m)
    t = p.value(m.fs.unit.liquid[0, 1].temperature)
    replay = replace(problem, T=t)
    outlet = eq.solve_equilibrium(model, replay)
    assert outlet.success and outlet.phase_count == 2, outlet.message
    h_out = _direct_system_enthalpy(model, replay, outlet)
    print(f"VL T {t} native {direct.temperature} H {h_in} {h_out}")
    assert abs(t - direct.temperature) <= 1e-4
    assert abs(h_out - h_in) <= 1e-8 * abs(h_in)
    audit = adapter.audit()[0, 1]
    assert audit["cold"]["status"] == "same" and audit["charge"]["status"] == "passed"
    assert audit["conserved_outlets"]
    assert all(c["status"] == "same" for c in audit["conserved_outlets"].values())


def test_reactive_ll_stage_matches_native_ph() -> None:
    if not supports_phase_enthalpy():
        assert engine.__version__ == "0.2.2"
        with pytest.raises(ValueError, match="needs phase_enthalpy"):
            _build_ll()
        return
    model, problem = reactive_ll()
    h_in = math.fsum(
        _native(model, _inlet(problem, i, t, feed))[1] for i, t, feed in ((0, 303.15, AQ), (1, 313.15, ORG))
    )
    direct, _, _ = _native(model, replace(problem, T=eq.Free(308.15), enthalpy_j=h_in))
    assert direct.temperature is not None and direct.phase_count == 2
    m = _build_ll()
    _solve_energy(m)
    t = p.value(m.fs.unit.aq[0, 1].temperature)
    _, h_out, _ = _native(model, replace(problem, T=t))
    print(f"LL T {t} native {direct.temperature} H {h_in} {h_out}")
    assert abs(t - direct.temperature) <= 1e-4
    assert abs(h_out - h_in) <= 1e-8 * abs(h_in)
    audit = m.fs.unit.equilibrium_stages[0, 1].equilibrium.audit()
    assert audit["cold"]["status"] == "same" and audit["enthalpy"]["status"] == "same"
    assert audit["conserved_outlets"]
    assert all(c["status"] == "same" for c in audit["conserved_outlets"].values())
