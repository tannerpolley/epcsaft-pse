"""Pressure properties against installed Engine callbacks and the pinned packet inputs."""

import math
from typing import Any

import epcsaft as engine
import numpy as np
import pyomo.environ as p  # type: ignore[import-untyped]
import pytest
from engine_inputs import NACL, direct, halite_declaration, mixture, permittivity_model
from epcsaft.eos import property_asl_record
from epcsaft.idaes import (
    PropertyExternalFunction,
    asl_library,
    property_configuration,
    solid_saturation,
)
from idaes.core import FlowsheetBlock  # type: ignore[import-untyped]
from idaes.core.util import scaling as iscale  # type: ignore[import-untyped]
from idaes.models.properties.modular_properties.base.generic_property import (  # type: ignore[import-untyped]
    GenericParameterBlock,
)
from permittivity_checks import check_derivatives
from pyomo.contrib.pynumero.interfaces.pyomo_nlp import PyomoNLP  # type: ignore[import-untyped]
from pyomo.util.check_units import assert_units_consistent  # type: ignore[import-untyped]

from epcsaft_pse import ActivityReferenceError, EpcsaftBlock
from epcsaft_pse import _capabilities as caps

EXACT = "osmotic_pressure"
ESTIMATE = "osmotic_pressure_constant_volume"
BRINE = "held-cameretti-sadowski-2008/3"
CASES = {
    "N1": ("gross-2001-methane-ethane/3", ("methane", "ethane"), (0.3, 0.7)),
    "C1": (BRINE, NACL, (0.96, 0.02, 0.02)),
    "C2": (BRINE, ("water", "magnesium-cation", "chloride-anion"), (0.97, 0.01, 0.02)),
}
u = p.units
UNITS = {
    "mol/s": u.mol / u.s,
    "kg/s": u.kg / u.s,
    "mol/m³": u.mol / u.m**3,
    "kg/m³": u.kg / u.m**3,
    "mol/kg": u.mol / u.kg,
}
# These Held packets omit ionic molar masses. Supply them from the flowsheet.
ION_MASS = {"sodium-cation": 0.02298977, "magnesium-cation": 0.024305, "chloride-anion": 0.035453}


def case(case_id: str, basis: str, outputs: Any = None, packet: str | None = None, **options: Any) -> Any:
    source, ids, x = CASES[case_id]
    model = mixture(packet or source, ids)
    # Reversed flowsheet declaration order and non-Engine names exercise both maps.
    keys = tuple("fs_" + j for j in ids)
    m = p.ConcreteModel()
    m.T = p.Var(initialize=180 if case_id == "N1" else 298.15, units=u.K)
    m.P = p.Var(initialize=30 if case_id == "N1" else 1, units=u.bar)
    masses = [ION_MASS.get(j, mw) for j, mw in zip(ids, model.parameters.molar_masses)]
    if basis in ("kg/s", "kg/m³"):
        if case_id != "N1":
            m.mw_comp = p.Param(keys, initialize=dict(zip(keys, masses)), units=u.kg / u.mol)
        amounts = [a * mw for a, mw in zip(x, masses)]
    elif basis == "mol/kg":
        amounts = [a / (x[0] * masses[0]) for a in x]
    else:
        amounts = list(x)
    live = keys[1:] if basis == "mol/kg" else keys
    m.flow = p.Var(
        ["Liq"],
        list(reversed(live)),
        initialize={("Liq", k): a for k, a in zip(keys, amounts) if k in live},
        units=UNITS[basis],
    )
    if outputs is None:
        outputs = {
            ("density", None): None,
            ("molar_enthalpy", None): None,
            **{("ln_fugacity_coefficient", k): None for k in reversed(keys)},
        }
    m.b = EpcsaftBlock(
        model=model,
        state={"temperature": m.T, "pressure": m.P},
        composition=m.flow,
        index=("Liq",),
        species=dict(zip(keys, ids)),
        solvent=options.pop("solvent", keys[0]),
        counter_ion=keys[-1] if case_id != "N1" else None,
        outputs=outputs,
        **options,
    )
    return m


@pytest.mark.parametrize("basis", UNITS)
@pytest.mark.parametrize("case_id", CASES)
def test_five_bases_against_engine(case_id: str, basis: str) -> None:
    m = case(case_id, basis)
    model = m.b.config.model
    _, ids, x = CASES[case_id]
    ref = direct(model, p.value(m.T), p.value(m.P) * 1e5, x)
    expected: dict[tuple[str, str | None], float] = {
        ("density", None): ref.molar_density,
        ("molar_enthalpy", None): ref.results[0].value,
        **{("ln_fugacity_coefficient", "fs_" + j): row.value for j, row in zip(ids, ref.results[1:])},
    }
    if case_id == "N1":
        assert ref.molar_density == pytest.approx(19347.938101423977, rel=1e-10)
    assert_units_consistent(m)
    for scale in [1, 10] if basis != "mol/kg" else [1]:
        for v in m.flow.values():
            v.set_value(p.value(v) * scale)
        m.b.initialize()
        for key, target in expected.items():
            assert p.value(m.b.outputs[key]) == pytest.approx(target, rel=1e-10, abs=0)


def test_mass_discrepancy_binding_and_scaling() -> None:
    model = mixture(BRINE, NACL)
    m = p.ConcreteModel()
    m.flow = p.Var(
        NACL,
        initialize={"water": 0.96 * 0.018, **{k: 0.02 * ION_MASS[k] for k in NACL[1:]}},
        units=u.kg / u.s,
    )
    m.density = p.Var(units=u.kmol / u.m**3)
    iscale.set_scaling_factor(m.density, 0.5)
    with pytest.warns(UserWarning, match="Molar mass of water"):
        m.b = EpcsaftBlock(
            model=model,
            state={"temperature": 298.15, "pressure": 1e5},
            composition={j: m.flow[j] for j in NACL},
            counter_ion=NACL[-1],
            solvent="water",
            molar_masses={"water": 0.018, **ION_MASS},
            outputs={
                ("density", None): m.density,
                ("ln_water_activity", None): None,
                (ESTIMATE, None): None,
            },
        )
    m.b.initialize()
    assert_units_consistent(m)
    expected = direct(model, 298.15, 1e5, (0.96, 0.02, 0.02)).molar_density
    assert m.b.outputs["density", None] is m.density
    assert p.value(m.density) == pytest.approx(expected / 1000, rel=1e-10)
    for key, var in m.b.outputs.items():
        factor = {"density": 0.5, "ln_water_activity": 1}.get(key[0], 1 / p.value(var))
        assert iscale.get_scaling_factor(var) == pytest.approx(factor, rel=1e-12, abs=0)
        assert iscale.get_scaling_factor(m.b.output_constraints[key]) == factor
    m.flow["water"].set_value(2 * p.value(m.flow["water"]))
    m.b.update_scaling()
    pi = m.b.outputs[ESTIMATE, None]
    factor = iscale.get_scaling_factor(pi)
    assert not math.isclose(factor, 1 / p.value(pi), rel_tol=1e-6)
    m.b.initialize()
    assert factor == pytest.approx(1 / p.value(pi), rel=1e-12)
    assert iscale.get_scaling_factor(m.density) == 0.5


def callback() -> Any:
    return PropertyExternalFunction(library=str(asl_library()), function="epcsaft_pressure_property")


def test_counterion_elimination_and_audit() -> None:
    m = case("C2", "mol/s")
    m.b.initialize()
    prior = {k: p.value(v) for k, v in m.b.outputs.items()}
    chloride = m.flow["Liq", "fs_chloride-anion"]
    chloride.set_value(0.02 * (1 + 1e-9))
    m.b.initialize()
    assert {k: p.value(v) for k, v in m.b.outputs.items()} == prior
    model = m.b.config.model
    with pytest.raises(RuntimeError, match="non-electroneutral composition"):
        callback().evaluate(
            [298.15, 1e5, 0.97, 0.01, p.value(chloride), property_asl_record(model), "0", "0"]
        )
    chloride.set_value(0.02 * (1 + 1e-3))
    with pytest.raises(ValueError, match="Charge imbalance.*fs_chloride-anion"):
        m.b.initialize()
    audit = m.b.audit()
    assert audit["charge"]["status"] == "failed"
    assert audit["charge"]["delta"] == pytest.approx(0.00002 / (0.02 + 0.02002))
    assert audit["endpoint"]["status"] == "passed"
    assert audit["endpoint"]["result"].molar_density == pytest.approx(prior["density", None], rel=1e-10)
    assert {k: p.value(v) for k, v in m.b.outputs.items()} == prior


def test_negative_elimination_and_zero_ion_denominator() -> None:
    ids = ("water", "sodium-cation", "magnesium-cation", "chloride-anion")
    model = mixture(BRINE, ids)
    m = p.ConcreteModel()
    m.f = p.Var(ids, initialize=dict(zip(ids, [1, 0.01, 0.03, 0.02])))
    m.b = EpcsaftBlock(
        model=model,
        state={"temperature": 298.15, "pressure": 1e5},
        basis="mol/s",
        composition=m.f,
        counter_ion="sodium-cation",
        outputs={("density", None): None},
    )
    with pytest.raises(ValueError, match="sodium-cation: -0.04"):
        m.b.initialize()
    m.b.outputs["density", None].set_value(0)
    with pytest.raises(RuntimeError, match="negative|nonnegative"):
        p.value(m.b.output_constraints["density", None].body, exception=True)
    assert m.b.audit()["endpoint"]["status"] == "failed"
    for j in ids[1:]:
        m.f[j].set_value(0)
    assert m.b.audit()["charge"]["delta"] == 0


def test_water_and_osmotic_pressure_at_unit_molality() -> None:
    keys = [(s, None) for s in ("ln_water_activity", "water_activity", ESTIMATE)]
    m = case("C1", "mol/kg", outputs=dict.fromkeys(keys))
    for v in m.flow.values():
        v.set_value(1)
    m.b.initialize()
    model = m.b.config.model
    mw = model.parameters.molar_masses[0]
    x = np.array([1 / mw, 1, 1])
    x /= sum(x)
    solution = direct(model, 298.15, 1e5, x)
    pure = direct(model, 298.15, 1e5, [1, 0, 0])
    ln_aw = math.log(x[0]) + solution.results[1].value - pure.results[1].value
    got = [p.value(m.b.outputs[k]) for k in keys]
    assert got[0] == pytest.approx(ln_aw, rel=1e-10)
    assert got[1] == pytest.approx(0.9667314676618967, rel=1e-10)
    assert got[2] == pytest.approx(
        -engine.GAS_CONSTANT_J_PER_MOL_K * 298.15 * pure.molar_density * ln_aw, rel=1e-10
    )
    assert got[2] / 1e5 == pytest.approx(46.41786709101495, rel=1e-10)
    phi = model.reference(298.15, 1e5, solvent_fractions=[1, 0, 0]).solvent_activity(x=x).osmotic_coefficient
    assert phi == pytest.approx(0.9390505840082737, rel=1e-10)
    assert -got[0] / (2 * mw) == pytest.approx(phi, rel=1e-10)


def test_saturation_matches_engine_generic_package() -> None:
    key = ("saturation_index", "halite")
    declaration = halite_declaration()
    m = case("C1", "mol/s", {key: None}, "held-2014-strategy2/1", **declaration)
    m.T.set_value(310)
    m.b.initialize()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.params = GenericParameterBlock(
        **property_configuration(
            m.b.config.model,
            phases=("liquid",),
            state_bounds={},
            temperature_ref=298.15,
            pressure_ref=1e5,
            **declaration,
        )
    )
    m.fs.sb = m.fs.params.build_state_block([0], defined_state=True)
    sb = m.fs.sb[0]
    sb.temperature.set_value(310)
    sb.pressure.set_value(1e5)
    for j, x in zip(NACL, CASES["C1"][2]):
        sb.mole_frac_phase_comp["liquid", j].set_value(x)
    assert p.value(m.b.outputs[key]) == pytest.approx(p.value(solid_saturation(sb, "liquid", 0)), rel=1e-10)
    assert iscale.get_scaling_factor(m.b.outputs[key]) == 1


def test_first_order_and_ion_floor(caplog: pytest.LogCaptureFixture) -> None:
    key = (ESTIMATE, None)
    with caplog.at_level("INFO", logger="epcsaft_pse"):
        m = case("C1", "mol/s", {key: None}, derivatives="first_order", ion_floor=1e-12)
    assert m.b.derivatives == "first_order"
    assert m.b.pressure_property._function == "epcsaft_pressure_property_first_order"
    assert "fs_sodium-cation" in caplog.text and "fs_chloride-anion" in caplog.text
    for key_idx, v in m.flow.items():
        assert v.lb == (None if key_idx[-1] == "fs_water" else 1e-12)
    m.b.initialize()
    # The whole water reference and solution must be differentiable in this mode.
    m.obj = p.Objective(expr=m.b.outputs[key])
    nlp = PyomoNLP(m)
    jac = nlp.evaluate_jacobian().toarray()
    exact = case("C1", "mol/s", {key: None})
    exact.b.initialize()
    exact.obj = p.Objective(expr=exact.b.outputs[key])
    assert jac == pytest.approx(PyomoNLP(exact).evaluate_jacobian().toarray(), rel=1e-10)


def test_live_zero_ions_and_constant_reference() -> None:
    model = mixture(BRINE, NACL)
    args = [298.15, 1e5, 1.0, 0.0, 0.0, property_asl_record(model), "2", "0"]
    f = callback()
    with pytest.raises(RuntimeError, match="support_insertion"):
        f.evaluate_fgh(args, fixed=[False] * 5 + [True] * 3, fgh=2)
    val, grad, hess = f.evaluate_fgh(args, fixed=[False] * 2 + [True] * 6, fgh=2)
    assert np.all(np.isfinite([val, *grad[:2], *hess[:3]]))
    assert all(v != 0 for v in [*grad[:2], *hess[:3]])


@pytest.mark.parametrize(
    "case_id, key",
    [
        ("N1", ("density", None)),
        ("C1", ("ln_fugacity_coefficient", "fs_sodium-cation")),
        ("C2", ("molar_enthalpy", None)),
        ("C1", (ESTIMATE, None)),
        *([("C1", (EXACT, None))] if hasattr(engine, "OsmoticPressureStatus") else []),
        ("C1", ("saturation_index", "halite")),
    ],
)
def test_asl_jacobian_and_hessian(case_id: str, key: tuple[str, str | None]) -> None:
    options = halite_declaration() if key[0] == "saturation_index" else {}
    packet = "held-2014-strategy2/1" if options else None
    m = case(case_id, "kg/s", {key: None}, packet, **options)
    if key[0] == EXACT:
        m.P.set_value(500)  # bar, an admitted shifted pure-water endpoint
    if options:
        m.T.set_value(310)  # interior of the Clarke–Glew law
    m.b.initialize()
    output = m.b.outputs[key]
    output.set_value(0)
    m.obj = p.Objective(expr=output)
    nlp = PyomoNLP(m)
    nlp.set_duals(np.array([1.0]))
    base = nlp.get_primals().copy()
    gradient = nlp.evaluate_jacobian().toarray()[0]
    hessian = nlp.evaluate_hessian_lag().toarray()
    variables = nlp.get_pyomo_variables()
    # The named counter-ion is absent even from the nonlinear variable list.
    if case_id != "N1":
        assert all(v is not m.flow["Liq", "fs_chloride-anion"] for v in variables)
    output_col = nlp.get_primal_indices([output])[0]
    assert gradient[output_col] == 1
    assert np.all(hessian[output_col] == 0)
    np.testing.assert_array_equal(hessian, hessian.T)
    for j, var in enumerate(variables):
        if var is output:
            continue
        if var is m.T:
            h = 0.03 if key[0] in (ESTIMATE, EXACT) else 1e-3  # K
        elif var is m.P:
            # The common -log(P) terms cancel from SI and water activity. A
            # larger step resolves the remaining pressure curvature at 1 bar.
            h = 0.2 if key[0] in (ESTIMATE, EXACT, "saturation_index") else 1e-4  # bar
        else:
            h = base[j] * 1e-4  # relative mass flow
        offset = np.eye(len(base))[j] * h
        readings = []
        for point in (base + offset, base - offset):
            nlp.set_primals(point)
            readings.append((nlp.evaluate_constraints()[0], nlp.evaluate_jacobian().toarray()[0]))
        (fp, gp), (fm, gm) = readings
        pairs = [(gradient[j], fp, fm, 1e-6, var.name)]
        # Use the composition or temperature difference for mixed P entries,
        # as in the Engine's charged-record check. Each Hessian pair is tested.
        pairs.extend(
            (hessian[i, j], gp[i], gm[i], 1e-5, v.name)
            for i, v in enumerate(variables)
            if var is not m.P or v is m.P
        )
        for a, plus, minus, tau, direction in pairs:
            d = (plus - minus) / (2 * h)
            limit = tau * abs(a) + 10 * np.finfo(float).eps * (abs(plus) + abs(minus)) / (2 * h)
            assert abs(d - a) <= limit, (var.name, direction, d, a, limit)


@pytest.mark.parametrize(
    "change, error, message",
    [
        ({"mode": "equilibrium"}, TypeError, "problem"),
        ({"mode": "grey_box"}, ValueError, "mode"),
        ({"derivatives": "approximate"}, ValueError, "derivatives"),
        ({"counter_ion": None}, ValueError, "counter_ion"),
        ({"counter_ion": "water"}, ValueError, "counter_ion"),
        ({"phase": "vapor"}, ValueError, "charged record"),
        ({"basis": "kg/s"}, ValueError, "no molar mass for sodium-cation"),
        ({"basis": None}, ValueError, "basis"),
        ({"species": {"sodium-cation": "water"}}, ValueError, "one-to-one"),
    ],
)
def test_declaration_refusals(change: dict[str, Any], error: type[Exception], message: str) -> None:
    m = p.ConcreteModel()
    inputs = {
        "model": mixture(BRINE, NACL),
        "state": {"temperature": 298.15, "pressure": 1e5},
        "composition": dict(zip(NACL, (0.96, 0.02, 0.02))),
        "counter_ion": "chloride-anion",
        "basis": "mol/s",
        "outputs": {("density", None): None},
    }
    with pytest.raises(error, match=message):
        m.b = EpcsaftBlock(**(inputs | change))


def test_bad_state_units() -> None:
    from pyomo.core.base.units_container import UnitsError  # type: ignore[import-untyped]

    m = p.ConcreteModel()
    with pytest.raises(UnitsError):
        m.b = EpcsaftBlock(
            model=mixture(BRINE, NACL),
            state={"temperature": 298.15 * u.K, "pressure": 1 * u.m},
            composition=dict(zip(NACL, (0.96, 0.02, 0.02))),
            basis="mol/s",
            counter_ion="chloride-anion",
            outputs={("density", None): None},
        )


def test_explicit_vapor_branch() -> None:
    key = ("density", None)
    m = case("N1", "mol/s", {key: None}, phase="vapor")
    m.T.set_value(250)
    m.P.set_value(10)
    m.b.initialize()
    endpoint = m.b.audit()["endpoint"]
    assert endpoint["result"].diagnostics.returned_branch == engine.DensityBranch.Vapor
    assert p.value(m.b.outputs[key]) == pytest.approx(endpoint["result"].molar_density, rel=1e-10)
    density = p.value(m.b.outputs[key])
    m.T.set_value(160)  # the single stable root is liquid at 1 MPa
    failed = m.b.audit()["endpoint"]
    assert failed["status"] == "failed" and "branch_mismatch" in failed["message"]
    assert p.value(m.b.outputs[key]) == density


def test_molality_and_partial_molar_mass_warnings() -> None:
    model = mixture(BRINE, NACL)
    # Molality warns on owner mw_comp solvent mismatch while keeping Engine 1/M_w.
    m = p.ConcreteModel()
    m.mw_comp = p.Param(
        NACL, initialize={"water": 0.018, **{k: ION_MASS[k] for k in NACL[1:]}}, units=u.kg / u.mol
    )
    m.molality = p.Var(NACL[1:], initialize={k: 1.0 for k in NACL[1:]}, units=u.mol / u.kg)
    with pytest.warns(UserWarning, match="Molar mass of water"):
        m.b = EpcsaftBlock(
            model=model,
            state={"temperature": 298.15, "pressure": 1e5},
            composition=m.molality,
            counter_ion=NACL[-1],
            solvent="water",
            outputs={("water_activity", None): None},
        )
    m.b.initialize()
    assert p.value(m.b.outputs["water_activity", None]) == pytest.approx(0.9667314676618967, rel=1e-10)

    # Molality also warns when an explicit mismatched solvent mass is passed.
    m_explicit = p.ConcreteModel()
    m_explicit.molality = p.Var(NACL[1:], initialize={k: 1.0 for k in NACL[1:]}, units=u.mol / u.kg)
    with pytest.warns(UserWarning, match="Molar mass of water"):
        m_explicit.b = EpcsaftBlock(
            model=model,
            state={"temperature": 298.15, "pressure": 1e5},
            composition=m_explicit.molality,
            counter_ion=NACL[-1],
            solvent="water",
            molar_masses={"water": 0.018 * u.kg / u.mol},
            outputs={("water_activity", None): None},
        )

    # Partial molar_masses falls through to owner mw_comp for omitted species.
    m_partial = p.ConcreteModel()
    m_partial.mw_comp = p.Param(["water"], initialize={"water": 0.018}, units=u.kg / u.mol)
    m_partial.flow = p.Var(
        NACL,
        initialize={"water": 0.96 * 0.018, **{k: 0.02 * ION_MASS[k] for k in NACL[1:]}},
        units=u.kg / u.s,
    )
    with pytest.warns(UserWarning, match="Molar mass of water"):
        m_partial.b = EpcsaftBlock(
            model=model,
            state={"temperature": 298.15, "pressure": 1e5},
            composition=m_partial.flow,
            counter_ion=NACL[-1],
            molar_masses=ION_MASS,
            outputs={("density", None): None},
        )
    m_partial.b.initialize()
    expected = direct(model, 298.15, 1e5, (0.96, 0.02, 0.02)).molar_density
    assert p.value(m_partial.b.outputs["density", None]) == pytest.approx(expected, rel=1e-10)


def test_default_ion_floor_and_fixed_ion_bounds(caplog: pytest.LogCaptureFixture) -> None:
    model = mixture(BRINE, NACL)
    m = p.ConcreteModel()
    m.flow = p.Var(NACL, initialize={"water": 0.96, "sodium-cation": 0.02, "chloride-anion": 0.02}, units=u.mol / u.s)
    m.flow["sodium-cation"].fix(0.02)
    with caplog.at_level("INFO", logger="epcsaft_pse"):
        m.b = EpcsaftBlock(
            model=model,
            state={"temperature": 298.15 * u.K, "pressure": 1e5 * u.Pa},
            composition=m.flow,
            counter_ion="chloride-anion",
            solvent="water",
            outputs={(ESTIMATE, None): None},
        )
    assert m.flow["water"].lb is None
    assert m.flow["sodium-cation"].lb == 1e-20
    assert m.flow["chloride-anion"].lb == 1e-20
    assert "sodium-cation" in caplog.text and "chloride-anion" in caplog.text
    m.flow["sodium-cation"].unfix()
    assert m.flow["sodium-cation"].lb == 1e-20

    # Default floor keeps Ipopt optimal under bound_relax_factor=0 on unbounded ions.
    m.flow["water"].fix()
    m.flow["chloride-anion"].fix()
    m.b.initialize()
    m.obj = p.Objective(expr=m.b.outputs[ESTIMATE, None])
    solver = p.SolverFactory("ipopt")
    solver.options["bound_relax_factor"] = 0.0
    result = solver.solve(m, tee=False)
    assert result.solver.termination_condition == p.TerminationCondition.optimal

    # Tighter caller bounds are preserved and ion_floor=None opts out.
    m_opt = p.ConcreteModel()
    m_opt.flow = p.Var(
        NACL,
        initialize={"water": 0.96, "sodium-cation": 0.02, "chloride-anion": 0.02},
        units=u.mol / u.s,
    )
    m_opt.flow["sodium-cation"].setlb(1e-3)
    m_opt.b = EpcsaftBlock(
        model=model,
        state={"temperature": 298.15 * u.K, "pressure": 1e5 * u.Pa},
        composition=m_opt.flow,
        counter_ion="chloride-anion",
        outputs={("density", None): None},
    )
    assert m_opt.flow["sodium-cation"].lb == 1e-3
    assert m_opt.flow["chloride-anion"].lb == 1e-20

    m_none = case("C1", "mol/s", {("density", None): None}, ion_floor=None)
    assert all(v.lb is None for v in m_none.flow.values())


@pytest.mark.parametrize(
    "case_id, name, solvent, phase, message",
    [
        ("C1", EXACT, None, "liquid", "explicit neutral solvent"),
        ("C1", "water_activity", None, "liquid", "explicit neutral solvent"),
        ("C1", ESTIMATE, "water", "liquid", "neutral flowsheet species"),
        ("C1", "solvent_activity", "fs_sodium-cation", "liquid", "neutral flowsheet species"),
        ("N1", "ln_solvent_activity", "fs_ethane", "vapor", "liquid phase"),
        ("N1", "ln_water_activity", "fs_ethane", "liquid", "require water"),
    ],
)
def test_solvent_declaration(case_id: str, name: str, solvent: str | None, phase: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        case(case_id, "mol/s", {(name, None): None}, solvent=solvent, phase=phase)


def test_renamed_solvent_molality_and_fixed_ionic_reference() -> None:
    model = mixture(BRINE, (NACL[1], NACL[0], NACL[2]))
    m = p.ConcreteModel()
    m.T = p.Var(initialize=298.15, units=u.K)
    m.T.fix()
    mean = ("ln_mean_activity_coefficient", ("Na", "Cl"))
    m.b = EpcsaftBlock(
        model=model, state={"temperature": m.T, "pressure": 3e6},
        species={"Cl": NACL[2], "Na": NACL[1], "H2O": "water"},
        composition={"Na": 1, "Cl": 1}, basis="mol/kg", solvent="H2O", counter_ion="Cl",
        outputs={mean: None, ("water_activity", None): None},
    )
    amounts = [1, 1 / model.parameters.molar_masses[1], 1]
    x = [n / sum(amounts) for n in amounts]
    for t in (298.15, 310):
        if t != 298.15:
            m.T.fix(t)
            if caps.ionic_reference_serializer() is None:
                with pytest.raises(ActivityReferenceError, match="refresh_activity_reference"):
                    m.b.initialize()
                m.b.refresh_activity_reference()
            else:
                assert p.value(m.b.activity_temperature) == t
        m.b.initialize()
        reference = model.reference(t, 1e5, solvent_fractions=[0, 1, 0], ions=NACL[1:], stoichiometry=(1, 1))
        phi = model.state(t, P=3e6, x=x, phase="liquid").log_fugacity_coefficient
        assert phi and phi[0] is not None and phi[2] is not None and reference.log_fugacity
        expected = (phi[0] + phi[2] - sum(reference.log_fugacity)) / 2 + math.log(30 * x[1])
        assert p.value(m.b.outputs[mean]) == pytest.approx(expected, rel=1e-10)
        solvent = model.reference(t, 3e6, solvent_fractions=[0, 1, 0])
        assert p.value(m.b.outputs["water_activity", None]) == pytest.approx(
            solvent.solvent_activity(x=x).solvent_activity, rel=1e-10
        )


# Both wheels identify as 0.2.2. Exercise the appropriate contract without skipped cases.
if not hasattr(engine, "OsmoticPressureStatus"):
    @pytest.mark.parametrize("name, solvent", [
        (EXACT, "fs_water"), ("solvent_activity", "fs_water"), ("speed_of_sound", None),
        (ESTIMATE, "fs_ethane"),
    ])
    def test_unsupported_engine_features(name: str, solvent: str | None) -> None:
        with pytest.raises(NotImplementedError, match=f"Installed Engine.*{name}"):
            case("N1" if solvent == "fs_ethane" else "C1", "mol/s", {(name, None): None}, solvent=solvent)

else:
    @pytest.mark.parametrize("mode", ["exact", "first_order"])
    @pytest.mark.parametrize("refusal_first", [True, False])
    def test_ethane_solvent_and_independent_pressure_rows(mode: str, refusal_first: bool) -> None:
        names = (EXACT, ESTIMATE, "ln_solvent_activity", "solvent_activity")
        order = names if refusal_first else names[::-1]
        m = case("N1", "mol/s", {(k, None): None for k in order}, solvent="fs_ethane", derivatives=mode)
        m.T.set_value(200)
        m.P.set_value(500)
        m.flow["Liq", "fs_ethane"].set_value(1.70)
        m.b.initialize()
        assert_units_consistent(m)
        model = m.b.config.model
        ref = model.reference(200, 5e7, solvent_fractions=[0, 1])
        x = [0.15, 0.85]
        exact = ref.osmotic_pressure(x=x, solvent="ethane")
        estimate = ref.osmotic_pressure_constant_volume(x=x, solvent="ethane")
        activity = ref.solvent_activity(x=x).solvent_activity
        got = [p.value(m.b.outputs[k, None]) for k in names]
        assert got == pytest.approx([exact.value, estimate, math.log(activity), activity], rel=1e-10)
        assert 0 < got[0] < got[1]
        assert u.convert(m.b.outputs[EXACT, None], to_units=u.bar)() == pytest.approx(exact.value / 1e5)
        log_key = ("ln_solvent_activity", None)
        iscale.set_scaling_factor(m.b.outputs[log_key], 3)
        iscale.set_scaling_factor(m.b.output_constraints[log_key], 4)
        for pressure, refresh in [(1, m.b.initialize), (2, m.b.update_scaling)]:
            m.P.set_value(pressure)
            with pytest.raises(RuntimeError, match="NoCrossing"):
                refresh()
            ref = model.reference(200, pressure * 1e5, solvent_fractions=[0, 1])
            estimate = ref.osmotic_pressure_constant_volume(x=x, solvent="ethane")
            activity = ref.solvent_activity(x=x).solvent_activity
            if pressure == 1:
                initialized = [estimate, math.log(activity), activity]
            # Scaling alone must leave the last initialized values unchanged.
            assert [p.value(m.b.outputs[k, None]) for k in names[1:]] == pytest.approx(initialized, rel=1e-10)
            assert m.b.outputs[EXACT, None].value is None
            for name, amount in ((ESTIMATE, estimate), ("solvent_activity", activity)):
                key = (name, None)
                for obj in (m.b.outputs[key], m.b.output_constraints[key]):
                    assert iscale.get_scaling_factor(obj) == pytest.approx(1 / amount, rel=1e-10, abs=0)
            assert iscale.get_scaling_factor(m.b.outputs[log_key]) == 3
            assert iscale.get_scaling_factor(m.b.output_constraints[log_key]) == 4
        m.flow["Liq", "fs_methane"].set_value(0)
        m.b.initialize()
        assert [p.value(m.b.outputs[k, None]) for k in names] == [0, 0, 0, 1]


    def test_exact_water_refusals() -> None:
        model = mixture(BRINE, NACL)
        for t, pressure, x, options, status in (
            (650, 100, [1, 0, 0], None, "PressureLimit"),
            (298.15, 5e7, [0.92, 0.04, 0.04], {"EQUILIBRIUM_ROW_RESIDUAL": math.ulp(1.0)**2}, "Unresolved"),
        ):
            m = p.ConcreteModel()
            m.b = EpcsaftBlock(
                model=engine.Mixture(model.parameters, solver_options=options),
                state={"temperature": t, "pressure": pressure},
                composition=dict(zip(NACL, x)), basis="mol/s", solvent="water", counter_ion=NACL[-1],
                outputs={(EXACT, None): None},
            )
            with pytest.raises(RuntimeError, match=status):
                m.b.initialize()


    def test_responses_without_solvent_in_both_derivative_modes() -> None:
        units = {
            "compressibility_factor": u.dimensionless,
            "speed_of_sound": u.m / u.s,
            "isothermal_compressibility": u.Pa**-1,
            "isobaric_expansivity": u.K**-1,
            "joule_thomson_coefficient": u.K / u.Pa,
        }
        observables = [getattr(engine.PropertyObservable, name.title().replace("_", "")) for name in units]
        bar = engine.PressureActionDirection(pressure=1e5, composition=[0, 0])
        for mode in ("exact", "first_order"):
            m = case("N1", "mol/s", {(k, None): None for k in units}, solvent=None, derivatives=mode)
            m.T.set_value(200)
            m.P.set_value(500)
            m.flow["Liq", "fs_ethane"].set_value(1.70)
            m.b.initialize()
            assert_units_consistent(m)
            model = m.b.config.model
            m.obj = p.Objective(expr=m.b.outputs["compressibility_factor", None])
            nlp = PyomoNLP(m)
            col = nlp.get_primal_indices([m.P])[0]
            jac = nlp.evaluate_jacobian().toarray()
            for order in ([1, 2] if mode == "exact" else [1]):
                native = model.pressure_actions(
                    200, 5e7, x=[0.15, 0.85], phase="liquid", observables=observables, directions=[bar] * order
                )
                for (name, unit), expected in zip(units.items(), native.results, strict=True):
                    key = (name, None)
                    row = nlp.get_constraint_indices([m.b.output_constraints[key]])[0]
                    if order == 1:
                        value = u.convert(m.b.outputs[key], to_units=unit)
                        assert p.value(value) == pytest.approx(expected.value, rel=1e-10, abs=0)
                        derivative = -jac[row, col]  # residual = output − callback
                    else:
                        nlp.set_duals(np.eye(len(units))[row])
                        derivative = -nlp.evaluate_hessian_lag().toarray()[col, col]
                    assert derivative == pytest.approx(expected.action, rel=1e-10, abs=0)


@pytest.mark.parametrize("refusal_first", [True, False])
def test_vapor_mechanical_response_without_calorics(refusal_first: bool) -> None:
    model = engine.Mixture(mixture(*CASES["N1"][:2]).parameters)
    m = p.ConcreteModel()
    m.P = p.Var(units=u.Pa)
    m.specification = p.Var()
    m.specification.fix(300)
    if hasattr(engine, "OsmoticPressureStatus"):
        caloric, mechanical = "speed_of_sound", "compressibility_factor"
    else:  # Historical wheel exposes only the original rows.
        caloric, mechanical = "molar_enthalpy", "density"
    key = (mechanical, None)
    outputs = {(caloric, None): m.specification, key: None}
    m.b = EpcsaftBlock(
        model=model, phase="vapor", state={"temperature": 250, "pressure": m.P},
        composition={"methane": 0.3, "ethane": 0.7}, basis="mol/s",
        outputs=outputs if refusal_first else dict(reversed(outputs.items())),
    )
    for pressure in (1e6, 5e5):
        m.P.set_value(pressure)
        with pytest.raises(RuntimeError, match="(?i)missing_?thermochemistry"):
            m.b.initialize()
        state = model.state(250, P=pressure, x=[0.3, 0.7], phase="vapor", derived_properties=True)
        expected = state.molar_density if mechanical == "density" else state.compressibility_factor
        assert p.value(m.b.outputs[key]) == pytest.approx(expected, rel=1e-10)
        for obj in (m.b.outputs[key], m.b.output_constraints[key]):
            assert iscale.get_scaling_factor(obj) == pytest.approx(1 / expected, rel=1e-10)
        assert m.specification.fixed and m.specification.value == 300 and m.specification.stale


@pytest.mark.parametrize("density", [False, True])
@pytest.mark.parametrize("mode", ["exact", "first_order"])
def test_bulk_relative_permittivity(density: bool, mode: str) -> None:
    model = permittivity_model(density)
    names = model.component_ids
    x = [0.98, 0.003, 0.007, 0.01]
    m = p.ConcreteModel()
    m.T = p.Var(initialize=303.15, units=u.K)
    m.P = p.Var(initialize=4e5, units=u.Pa)
    m.flow = p.Var(names, initialize=dict(zip(names, x, strict=True)), units=u.mol / u.s)
    key = ("bulk_relative_permittivity", None)
    state = model.state(p.value(m.T), P=p.value(m.P), x=x, phase="liquid")
    if density:
        # Yang 2024 Table 6, solvent molar density in mol/L.
        expected = 1 + 0.3777 * state.molar_density * x[0] / 1000 * (1403 / p.value(m.T) - 1)
    else:
        dt = p.value(m.T) - 298.15
        water = 78.41043478578715 - 0.36133766233691506 * dt + 0.00076555618295 * dt**2
        expected = water / (1 + 4.84869223079712 * sum(x[1:]))
    assert state.bulk_relative_permittivity == pytest.approx(expected, rel=1e-10)

    def attach() -> None:
        m.b = EpcsaftBlock(
            model=model, state={"temperature": m.T, "pressure": m.P}, composition=m.flow,
            species={j: j for j in names}, counter_ion=names[-1], outputs={key: None}, derivatives=mode,
        )

    if not caps.supports_bulk_relative_permittivity():
        with pytest.raises(NotImplementedError, match=key[0]):
            attach()
        return
    attach()
    m.b.initialize()
    output = m.b.outputs[key]
    assert p.value(output) == pytest.approx(state.bulk_relative_permittivity, rel=1e-10)
    assert iscale.get_scaling_factor(output) == pytest.approx(1 / expected)
    assert m.b.audit()["charge"]["status"] == "passed"
    if mode == "exact":
        check_derivatives(m, m.b._expressions[key], m.T, m.P, [m.flow[j] for j in names[:-1]], density)


def test_undeclared_permittivity() -> None:
    key = ("bulk_relative_permittivity", None)
    if not caps.supports_bulk_relative_permittivity():
        with pytest.raises(NotImplementedError, match=key[0]):
            case("N1", "mol/s", {key: None})
        return
    m = case("N1", "mol/s", {key: None})
    with pytest.raises(RuntimeError, match="epcsaft_property:"):
        m.b.initialize()
