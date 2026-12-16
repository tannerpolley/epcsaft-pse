"""WaterTAP S5 and IDAES S7 adapter acceptance on native Engine records."""

from os import environ
from pathlib import Path
from typing import Any

import epcsaft as engine
import pyomo.environ as p  # type: ignore[import-untyped]
import pytest
from engine_inputs import NACL, direct, halite_declaration, mixture, packet_root
from epcsaft.idaes import asl_library, solve_with_diagnostics
from idaes.core import FlowsheetBlock, MaterialFlowBasis  # type: ignore[import-untyped]
from idaes.core.solvers import get_solver  # type: ignore[import-untyped]
from idaes.models.properties.modular_properties.base.generic_property import (  # type: ignore[import-untyped]
    GenericParameterBlock,
)
from idaes.models.properties.modular_properties.state_definitions import FcTP, FTPx  # type: ignore[import-untyped]
from idaes.models.unit_models import Mixer, MomentumMixingType  # type: ignore[import-untyped]
from watertap.property_models.multicomp_aq_sol_prop_pack import MCASParameterBlock  # type: ignore[import-untyped]

from epcsaft_pse import (
    adapt_generic,
    adapt_mcas,
    generic_property_configuration,
    get_coupled_cyipopt_solver,
)

BRINE = "held-cameretti-sadowski-2008/3"
MCAS_KEYS = ("H2O", "Na_+", "Cl_-")
SPECIES = dict(zip(MCAS_KEYS, NACL, strict=True))
T, P = 298.15, 1e5
C1 = (0.96, 0.02, 0.02)
SI = ("saturation_index", "halite")


def output_keys(species: tuple[str, ...]) -> dict[tuple[str, str | None], None]:
    return {
        ("density", None): None,
        ("molar_enthalpy", None): None,
        **{("ln_fugacity_coefficient", j): None for j in species},
    }


def mcas_state(
    *, basis: MaterialFlowBasis = MaterialFlowBasis.molar, water_mass: float | None = None
) -> tuple[Any, Any]:
    m = p.ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    masses = {"Na_+": 0.02298977, "Cl_-": 0.035453}
    if water_mass is not None:
        masses["H2O"] = water_mass
    m.fs.params = MCASParameterBlock(
        solute_list=["Cl_-", "Na_+"],
        mw_data=masses,
        charge={"Cl_-": -1, "Na_+": 1},
        material_flow_basis=basis,
    )
    m.fs.states = m.fs.params.build_state_block([0], defined_state=True)
    sb = m.fs.states[0]
    sb.temperature.fix(T)
    sb.pressure.fix(P)
    return m, sb


def test_mcas_f3_with_flowsheet_makeup() -> None:
    model = engine.Mixture(engine.Parameters.from_packets(packet_root(), [("held-2014-strategy2/1", NACL)]))
    mw = model.parameters.molar_masses[0]
    m, sb = mcas_state(water_mass=mw)
    sb.pressure.fix(101325)
    water, sodium, chloride = (sb.flow_mol_phase_comp["Liq", j] for j in MCAS_KEYS)
    water.fix(1 / mw)
    sodium.fix(4)
    chloride.fix(4.04)
    m.brine = adapt_mcas(
        sb,
        model=model,
        species=SPECIES,
        counter_ion="Cl_-",
        outputs={SI: None},
        **halite_declaration(version=1),
    )
    with pytest.raises(ValueError, match=r"Charge imbalance for Cl_-"):
        m.brine.initialize()
    charge = m.brine.audit()["charge"]
    assert charge["status"] == "failed"
    assert charge["delta"] == pytest.approx(0.04 / 8.04)
    assert chloride.fixed and p.value(chloride) == 4.04

    sb.assert_electroneutrality(adjust_by_ion="Cl_-", tee=False)
    assert chloride.fixed and p.value(chloride) == pytest.approx(4.0, rel=1e-10)
    m.brine.initialize()
    assert m.brine.audit()["charge"]["status"] == "passed"
    sodium.unfix()
    chloride.unfix()
    m.neutrality = p.Constraint(expr=sodium == chloride)
    m.brine.outputs[SI].fix(0)
    solver = get_coupled_cyipopt_solver(m, tol=1e-12, constr_viol_tol=1e-12)
    assert solver.options.tol == solver.options.constr_viol_tol == 1e-12
    p.assert_optimal_termination(solver.solve(m))
    audit = m.brine.audit()
    assert audit["charge"]["status"] == audit["endpoint"]["status"] == "passed"
    molality = p.value(sodium / (water * mw))
    print(f"MCAS F3 molality={molality:.15g}, initial charge imbalance={charge['delta']:.8g}")
    assert molality == pytest.approx(6.29890460910619, rel=1e-10)


def test_mcas_mass_and_molar_states() -> None:
    model = mixture(BRINE, NACL)
    outputs = output_keys(MCAS_KEYS)
    rows = []
    for basis in (MaterialFlowBasis.molar, MaterialFlowBasis.mass):
        m, sb = mcas_state(basis=basis)
        for key, x in zip(MCAS_KEYS, C1, strict=True):
            if basis == MaterialFlowBasis.molar:
                sb.flow_mol_phase_comp["Liq", key].fix(x)
            else:
                sb.flow_mass_phase_comp["Liq", key].fix(x * p.value(sb.mw_comp[key]))
        with pytest.warns(UserWarning, match=r"Molar mass of H2O is 0\.018 kg/mol"):
            m.brine = adapt_mcas(sb, model=model, species=SPECIES, counter_ion="Cl_-", outputs=outputs)
        m.brine.initialize()
        rows.append([p.value(m.brine.outputs[key]) for key in outputs])
        if basis == MaterialFlowBasis.mass:
            with pytest.warns(UserWarning, match="Molar mass of H2O"):
                m.concentration = adapt_mcas(
                    sb,
                    model=model,
                    species=SPECIES,
                    counter_ion="Cl_-",
                    outputs=outputs,
                    composition="conc_mass_phase_comp",
                )
            p.assert_optimal_termination(get_solver().solve(sb))
            m.concentration.initialize()
            rows.append([p.value(m.concentration.outputs[key]) for key in outputs])
    expected = direct(model, T, P, C1)
    assert rows[0] == pytest.approx(
        [expected.molar_density, *(r.value for r in expected.results)], rel=1e-10
    )
    print(f"MCAS molar, mass and concentration rows={rows}")
    for row in rows[1:]:
        assert row == pytest.approx(rows[0], rel=1e-10)


@pytest.mark.parametrize("options", [{}, {"solvent": "H2O"}], ids=["inferred", "explicit"])
def test_mcas_water_activity(options: dict[str, Any]) -> None:
    model = mixture(BRINE, NACL)
    m, sb = mcas_state(water_mass=model.parameters.molar_masses[0])
    for key, x in zip(MCAS_KEYS, C1, strict=True):
        sb.flow_mol_phase_comp["Liq", key].fix(x)
    output = ("water_activity", None)
    m.brine = adapt_mcas(sb, model=model, species=SPECIES, counter_ion="Cl_-", outputs={output: None}, **options)
    m.brine.initialize()
    water = model.reference(T, P, solvent_fractions=[1, 0, 0])
    assert p.value(m.brine.outputs[output]) == pytest.approx(water.solvent_activity(x=C1).solvent_activity, rel=1e-10)


def test_mcas_invalid_solvent() -> None:
    model = mixture(BRINE, NACL)
    m, sb = mcas_state(water_mass=model.parameters.molar_masses[0])
    with pytest.raises(ValueError, match="neutral flowsheet species"):
        m.brine = adapt_mcas(
            sb, model=model, species=SPECIES, counter_ion="Cl_-", solvent="Na_+", outputs={("water_activity", None): None}
        )


def test_mcas_charge_mismatch() -> None:
    model = mixture(BRINE, NACL)
    m, sb = mcas_state(water_mass=model.parameters.molar_masses[0])
    sb.charge_comp["Na_+"] = 2
    with pytest.raises(ValueError, match=r"MCAS charge_comp for Na_\+ is 2, but Engine charge .* is 1"):
        m.brine = adapt_mcas(
            sb, model=model, species=SPECIES, counter_ion="Cl_-", outputs={("density", None): None}
        )


def test_mcas_negative_elimination() -> None:
    names = (*NACL, "potassium-cation")
    model = mixture("held-2014-strategy2/2", names)
    m = p.ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    keys = (*MCAS_KEYS, "K_+")
    # Eliminating sodium gives n_Na = n_Cl - n_K = -0.01 mol/s.
    m.fs.params = MCASParameterBlock(
        solute_list=list(keys[1:]),
        mw_data={"H2O": model.parameters.molar_masses[0]},
    )
    m.fs.states = m.fs.params.build_state_block([0], defined_state=True)
    sb = m.fs.states[0]
    sb.temperature.fix(T)
    sb.pressure.fix(P)
    for key, x in zip(keys, (0.95, 0.02, 0.01, 0.02), strict=True):
        sb.flow_mol_phase_comp["Liq", key].fix(x)
    m.brine = adapt_mcas(
        sb,
        model=model,
        species=dict(zip(keys, names, strict=True)),
        counter_ion="Na_+",
        outputs={("density", None): None},
    )
    with pytest.raises(ValueError, match=r"Negative eliminated weight for Na_\+: -0\.01"):
        m.brine.initialize()
    assert m.brine.audit()["charge"]["status"] == "failed"
    assert p.value(sb.flow_mol_phase_comp["Liq", "Na_+"]) == 0.02


def generic_package(
    model: engine.Mixture,
    definition: Any,
    *,
    temperature: tuple[float, float, float] = (273.15, T, 373.15),
    pressure: tuple[float, float, float] = (5e4, P, 1e6),
) -> Any:
    m = p.ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    flow = "flow_mol_comp" if definition is FcTP else "flow_mol"
    m.fs.params = GenericParameterBlock(
        **generic_property_configuration(
            model,
            state_definition=definition,
            phases=("liquid",),
            temperature_ref=T,
            pressure_ref=P,
            state_bounds={flow: (0, 1, 10), "temperature": temperature, "pressure": pressure},
        )
    )
    return m


def set_generic_composition(
    sb: Any, ids: tuple[str, ...], x: tuple[float, ...], *, flow: float = 1
) -> None:
    sb.flow_mol_phase["liquid"].set_value(flow)
    for j, amount in zip(ids, x, strict=True):
        sb.mole_frac_comp[j].set_value(amount)
        sb.mole_frac_phase_comp["liquid", j].set_value(amount)


def test_generic_fctp_matches_ftpx_and_engine_at_c1() -> None:
    model = mixture(BRINE, NACL)
    outputs = output_keys(NACL)
    rows = []
    for definition in (FTPx, FcTP):
        m = generic_package(model, definition)
        m.fs.states = m.fs.params.build_state_block([0], defined_state=True)
        sb = m.fs.states[0]
        if definition is FcTP:
            for j, amount in zip(NACL, C1, strict=True):
                sb.flow_mol_comp[j].fix(amount)
        set_generic_composition(sb, NACL, C1)
        m.brine = adapt_generic(sb, model=model, outputs=outputs)
        m.brine.initialize()
        rows.append([p.value(m.brine.outputs[key]) for key in outputs])
        assert rows[-1][:2] == pytest.approx(
            [p.value(sb.dens_mol_phase["liquid"]), p.value(sb.enth_mol_phase["liquid"])], rel=1e-10
        )
        assert "charge" not in m.brine.audit()
    expected = direct(model, T, P, C1)
    assert rows[0] == pytest.approx(
        [expected.molar_density, *(r.value for r in expected.results)], rel=1e-10
    )
    print(f"C1 FTPx and FcTP rows={rows}")
    assert rows[1] == pytest.approx(rows[0], rel=1e-10)

    # The Generic route passes the actual chloride flow straight to the Engine.
    sb.flow_mol_comp[NACL[-1]].set_value(0.0202)
    with pytest.raises(RuntimeError, match="non-electroneutral composition"):
        m.brine.initialize()


def test_generic_neutral_mixture() -> None:
    ids = ("methane", "ethane")
    model = mixture("gross-2001-methane-ethane/3", ids)
    m = generic_package(model, FcTP, temperature=(150, 180, 350), pressure=(5e4, 3e6, 5e6))
    m.fs.states = m.fs.params.build_state_block([0], defined_state=True)
    sb = m.fs.states[0]
    for j, amount in zip(ids, (0.3, 0.7), strict=True):
        sb.flow_mol_comp[j].fix(amount)
    m.properties = adapt_generic(sb, model=model, outputs={("density", None): None})
    m.properties.initialize()
    assert p.value(m.properties.outputs["density", None]) == pytest.approx(19347.938101423977, rel=1e-10)


def test_generic_fctp_mgcl2_mixer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ids = ("water", "magnesium-cation", "chloride-anion")
    model = mixture(BRINE, ids)
    m = generic_package(model, FcTP)
    m.fs.mix = Mixer(
        property_package=m.fs.params,
        inlet_list=["in1", "in2"],
        momentum_mixing_type=MomentumMixingType.equality,
    )
    mix = m.fs.mix
    states = (mix.in1_state[0], mix.in2_state[0], mix.mixed_state[0])
    inlets = (((0.94, 0.02, 0.04), 298.15), ((0.955, 0.015, 0.03), 303.15))
    for sb, (x, temperature) in zip(states[:2], inlets, strict=True):
        for j, amount in zip(ids, x, strict=True):
            sb.flow_mol_comp[j].fix(amount)
        sb.temperature.fix(temperature)
        set_generic_composition(sb, ids, x)
    states[0].pressure.fix(P)  # The mixer supplies the second inlet pressure.
    outlet = states[2]
    # Initialize from the mixer material balances while leaving T for the solver.
    amounts = [sum(p.value(sb.flow_mol_comp[j]) for sb in states[:2]) for j in ids]
    for j, amount in zip(ids, amounts, strict=True):
        outlet.flow_mol_comp[j].set_value(amount)
    total = sum(amounts)
    set_generic_composition(outlet, ids, tuple(n / total for n in amounts), flow=total)
    # Initialize the apparent-species state before coupling the mixer.
    for sb in states:
        sb.parent_component().initialize()
    lib = str(asl_library())
    monkeypatch.setenv("AMPLFUNC", "\n".join(filter(None, (environ.get("AMPLFUNC"), lib))))
    log = tmp_path / "ipopt_mgcl2.log"
    solve_with_diagnostics(get_solver(), m, logfile=log, endpoints=((outlet, "liquid"),))
    assert "epcsaft_property failure" not in log.read_text()

    x_out = tuple(p.value(outlet.mole_frac_comp[j]) for j in ids)
    enthalpy_flows = [
        p.value(sb.flow_mol)
        * direct(
            model,
            p.value(sb.temperature),
            p.value(sb.pressure),
            [p.value(sb.mole_frac_comp[j]) for j in ids],
        )
        .results[0]
        .value
        for sb in states
    ]
    h_in, h_in2, h_out = enthalpy_flows
    residual = h_in + h_in2 - h_out
    relative = abs(residual) / (abs(h_in) + abs(h_in2))
    print(
        f"FcTP MgCl2 outlet x={x_out}, T={p.value(outlet.temperature):.9g} K, "
        f"energy residual={residual:.8g} W, relative={relative:.8g}"
    )
    assert x_out == pytest.approx((0.9475, 0.0175, 0.035), abs=1e-10)
    assert relative <= 1e-8
