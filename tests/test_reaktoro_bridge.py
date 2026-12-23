"""Bridge acceptance on real process states, including a shared CyIpopt solve."""

import subprocess
import sys
from typing import Any

import pyomo.environ as p  # type: ignore[import-untyped]
import pytest
from engine_inputs import NACL, halite_declaration, mixture
from idaes.core import MaterialFlowBasis  # type: ignore[import-untyped]
from idaes.core.util.model_statistics import degrees_of_freedom  # type: ignore[import-untyped]
from idaes.models.properties.modular_properties.state_definitions import FcTP, FTPx  # type: ignore[import-untyped]

from epcsaft_pse import adapt_mcas, get_coupled_cyipopt_solver
from epcsaft_pse.reaktoro import (
    ReaktoroBridgeError,
    aqueous_phase,
    charge_balance,
    closure,
    element_amounts,
    initialize_coupled,
    species_map,
    stream_amounts,
)

NAMES = {"H2O": "H2O", "Na_+": "Na+", "Cl_-": "Cl-"}
ENGINE = dict(zip(NAMES.values(), NACL, strict=True))
FEED = {"H2O": 0.5, "Na_+": 0.25, "Cl_-": 0.25}
u = p.units


@pytest.mark.parametrize("both", [True, False])
def test_lazy_import_and_helpful_refusal(both: bool) -> None:
    script = f"""
import sys
sys.modules['reaktoro'] = None
if {both}:
    sys.modules['reaktoro_pse'] = None
import epcsaft_pse
import epcsaft_pse.reaktoro as bridge
try:
    bridge.species_map(None, None, {{}})
except ModuleNotFoundError as error:
    assert 'epcsaft-pse[reaktoro]' in str(error), error
    if not {both}:
        assert 'conda-forge reaktoro' in str(error), error
else:
    raise AssertionError("Expected a missing-extra error")
"""
    subprocess.run([sys.executable, "-c", script], check=True)


@pytest.fixture(scope="module")
def db() -> Any:
    pytest.importorskip("reaktoro_pse")
    return pytest.importorskip("reaktoro").PhreeqcDatabase("pitzer.dat")


def test_species_identities_and_modifier_projection(db: Any) -> None:
    model = mixture("held-2014-strategy2/1", NACL)
    mapping = species_map(db, model, ENGINE)
    assert mapping.water == ("H2O", model.parameters.molar_masses[0], 0.018016)
    assert mapping.elements["H2O"] == {"H": 2, "O": 1}
    assert mapping.charges == {"H2O": 0, "Na+": 1, "Cl-": -1}
    for bad, match in [
        ({"Na+": NACL[2], "Cl-": NACL[1]}, "Charge mismatch"),
        ({"Na+": NACL[2]}, "one-to-one"),
        ({"Na+": "no-such-id"}, "Unknown Engine"),
    ]:
        with pytest.raises(ReaktoroBridgeError, match=match):
            species_map(db, model, ENGINE | bad)
    with pytest.raises(ReaktoroBridgeError, match="Unknown Reaktoro"):
        species_map(db, model, {"H2O": NACL[0], "missing": NACL[1]})
    assert element_amounts({"Na": 1, "HCl": 2, "HCO3": 3}, db) == {"Na": 1, "H": 5, "Cl": 2, "C": 3, "O": 9}


def _round_trip(m: Any, source: Any, names: dict[str, str], feed: dict[str, float], db: Any, **options: Any) -> None:
    before = degrees_of_freedom(m)
    amounts = stream_amounts(source, names, **options)
    config = aqueous_phase(m, amounts)
    assert degrees_of_freedom(m) == before
    flows = config["composition"]
    assert all(var.is_variable_type() and u.convert(var, to_units=u.mol / u.s) is var for var in flows.values())
    values = {j: p.value(var) for j, var in flows.items()}
    expected = {names[j]: v for j, v in feed.items()}
    assert values["H2O"] == expected["H2O"]
    assert values == pytest.approx(expected, rel=1e-12, abs=0)
    elements = element_amounts(values, db, {j: j for j in values})
    assert elements == pytest.approx(element_amounts(feed, db, names), rel=1e-12, abs=0)
    charge = charge_balance(db.species().getWithName(j).charge() * v for j, v in values.items())
    assert abs(charge.residual_mol_s) <= 1e-12 * charge.scale_mol_s


@pytest.mark.parametrize("basis", [MaterialFlowBasis.mass, MaterialFlowBasis.molar])
def test_mcas_uses_source_water_mass(db: Any, basis: Any) -> None:
    from test_adapters import mcas_state

    m, state = mcas_state(basis=basis, water_mass=0.018)
    for j, amount in FEED.items():
        if basis == MaterialFlowBasis.mass:
            state.flow_mass_phase_comp["Liq", j].fix(amount * p.value(state.params.mw_comp[j]))
        else:
            state.flow_mol_phase_comp["Liq", j].fix(amount)
    _round_trip(m, state, NAMES, FEED, db)
    if basis == MaterialFlowBasis.mass:
        assert abs(0.018 / db.species().getWithName("H2O").molarMass() - 1) > 8e-4
        state.flow_mass_phase_comp["Liq", "H2O"].fix(2 * FEED["H2O"] * 0.018)
        assert abs(p.value(m.reaktoro_inlet_link["H2O"].body)) == pytest.approx(1)
    else:
        assert not hasattr(m, "reaktoro_inlet")


@pytest.mark.parametrize("definition", [FcTP, FTPx])
def test_generic_states(db: Any, definition: Any) -> None:
    from test_adapters import BRINE, generic_package, set_generic_composition

    m = generic_package(mixture(BRINE, NACL), definition)
    m.fs.states = m.fs.params.build_state_block([0], defined_state=True)
    state = m.fs.states[0]
    feed = dict(zip(NACL, FEED.values(), strict=True))
    if definition is FcTP:
        for j, value in feed.items():
            state.flow_mol_comp[j].fix(value)
    set_generic_composition(state, NACL, tuple(feed.values()))
    _round_trip(m, state, {j: name for name, j in ENGINE.items()}, feed, db, phase="liquid")


def test_ix_inlet(db: Any) -> None:
    from test_prommis import build_ix

    m = build_ix(adapt=False)
    state = m.fs.unit.process_flow.properties_in[0]
    names = {**NAMES, "Li_+": "Li+"}
    feed = {j: p.value(state.flow_mol_phase_comp["Liq", j]) for j in names}
    _round_trip(m, state, names, feed, db)


def test_indexed_var_and_mass_mapping(db: Any) -> None:
    m = p.ConcreteModel()
    m.flow = p.Var(FEED, initialize={j: n * 1000 for j, n in FEED.items()}, units=u.mmol / u.s)
    m.flow.fix()
    _round_trip(m, m.flow, NAMES, FEED, db)
    masses = {"H2O": 0.018, "Na_+": 0.023, "Cl_-": 0.03545}
    m = p.ConcreteModel()
    m.mass = p.Var(FEED, initialize={j: n * masses[j] for j, n in FEED.items()}, units=u.kg / u.s)
    m.mass.fix()
    flows = dict(m.mass.items())
    with pytest.raises(ReaktoroBridgeError, match="molar mass"):
        stream_amounts(flows, NAMES)
    with pytest.raises(ReaktoroBridgeError, match="molar mass"):
        aqueous_phase(m, flows)
    _round_trip(m, flows, NAMES, FEED, db, molar_masses=masses)


def test_coupled_mcas_and_standalone_parity(db: Any) -> None:
    from reaktoro_pse.reaktoro_block import ReaktoroBlock  # type: ignore[import-untyped]
    from test_adapters import SI, SPECIES, mcas_state

    model = mixture("held-2014-strategy2/1", NACL)
    mapping = species_map(db, model, ENGINE)
    water_mass = mapping.water[1]
    ionic = ("ionicStrength", None)

    def build(salt: float, coupled: bool) -> Any:
        m, state = mcas_state(water_mass=water_mass)
        state.pressure.fix(101325)
        flow = state.flow_mol_phase_comp
        flow["Liq", "H2O"].fix(1 / water_mass)
        for ion in ("Na_+", "Cl_-"):
            flow["Liq", ion].fix(salt)
        m.pH = p.Var(initialize=7)
        m.pH.fix()
        phase = (aqueous_phase(m, stream_amounts(state, NAMES)) if coupled else
                 {"composition": {j: flow["Liq", j] for j in NAMES},
                  "convert_to_rkt_species": True, "activity_model": "ActivityModelPitzer"})
        m.chemistry = ReaktoroBlock(
            database="PhreeqcDatabase", database_file="pitzer.dat", aqueous_phase=phase,
            system_state={"temperature": state.temperature, "pressure": state.pressure, "pH": m.pH},
            outputs={ionic: None},
        )
        if coupled:
            m.brine = adapt_mcas(state, model=model, species=SPECIES, counter_ion="Cl_-",
                                 outputs={SI: None}, **halite_declaration(version=1))
            initialize_coupled(m.chemistry, m.brine)
            flow["Liq", "Na_+"].unfix()
            flow["Liq", "Cl_-"].unfix()
            m.neutral = p.Constraint(expr=flow["Liq", "Na_+"] == flow["Liq", "Cl_-"])
            m.brine.outputs[SI].fix(0)
        else:
            m.chemistry.initialize()
        return m

    m = build(4, True)
    solver = get_coupled_cyipopt_solver(m, tol=1e-10, constr_viol_tol=1e-10)
    p.assert_optimal_termination(solver.solve(m))
    flow = m.fs.states[0].flow_mol_phase_comp
    salt = p.value(flow["Liq", "Na_+"])
    assert salt == pytest.approx(6.29890460910619, rel=1e-8)
    reference = build(salt, False)
    assert p.value(m.chemistry.outputs[ionic]) == pytest.approx(p.value(reference.chemistry.outputs[ionic]), rel=1e-8)
    result = closure(m.chemistry, {j: p.value(flow["Liq", j]) for j in NAMES}, names=NAMES, water=mapping.water)
    assert result["water_basis"]["relative_difference"] == pytest.approx(0.018016 / water_mass - 1)
    assert result["speciation_adjustment"] == {}
