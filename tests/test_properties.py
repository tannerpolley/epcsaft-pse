"""S3 acceptance cases. All packet data and callbacks belong to the pinned release."""

import json
import math
from pathlib import Path
from typing import Any

import epcsaft as engine
import numpy as np
import pyomo.environ as p  # type: ignore[import-untyped]
import pytest
from epcsaft import equilibrium as eq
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
from pyomo.contrib.pynumero.interfaces.pyomo_nlp import PyomoNLP  # type: ignore[import-untyped]
from pyomo.util.check_units import assert_units_consistent  # type: ignore[import-untyped]

from epcsaft_pse import EpcsaftBlock

PACKETS = Path(engine.provenance()[0]).parent / "data" / "packets"
BRINE = "held-cameretti-sadowski-2008/3"
NACL = ("water", "sodium-cation", "chloride-anion")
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


def mixture(packet: str, names: tuple[str, ...]) -> engine.Mixture:
    params = engine.Parameters.from_packets(PACKETS, [(packet, names)])
    # Constant Cp for an enthalpy interface test, with no claim to ion calorimetry.
    form = engine.IdealPolynomial([30.0, 0.0], 300.0, 1000.0, 50.0)
    interval = engine.IdealInterval(150, 350, True, True, engine.IdealCorrelation(form, 1e5))
    thermo = engine.ThermochemistryRecord(1e5, [[interval] for _ in names])
    return engine.Mixture(params, thermochemistry=thermo)


def direct(model: engine.Mixture, T: float, P: float, x: Any) -> Any:
    return model.pressure_actions(
        T,
        P,
        x=x,
        phase="liquid",
        directions=[engine.PressureActionDirection(composition=[0.0] * len(x))],
        observables=[
            engine.PropertyObservable.TotalEnthalpy,
            engine.PropertyObservable.LogFugacityCoefficient,
        ],
    )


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
        solvent=keys[0],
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
            molar_masses={"water": 0.018, **ION_MASS},
            outputs={
                ("density", None): m.density,
                ("ln_water_activity", None): None,
                ("osmotic_pressure", None): None,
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
    pi = m.b.outputs["osmotic_pressure", None]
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
    keys = [(s, None) for s in ("ln_water_activity", "water_activity", "osmotic_pressure")]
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


def halite_declaration() -> dict[str, Any]:
    solid = json.loads((PACKETS / "nist-janaf-1998-halite/2/parameters/parameters.json").read_text())[
        "solids"
    ][0]
    d = solid["dissolution"]
    law = eq.ReactionLogPolynomial(
        **d["coefficients"],
        reference_temperature=d["T_ref_K"],
        temperature_min=d["valid_K"][0],
        temperature_max=d["valid_K"][1],
        standard_state_id=d["source_basis"],
    )
    reference = eq.ReactionReference(
        eq.ReferenceSourceBasis.CommonMolalityInfiniteDilution, d["reference_pressure_Pa"]
    )
    halite = eq.Solid(
        "halite",
        formula=solid["formula"],
        correlation=law,
        reference=reference,
        molar_volume_m3_per_mol=solid["molar_volume_m3_per_mol"],
    )
    return {
        "solids": (halite,),
        "neutral_reference": eq.NeutralReference(
            solvent="water", standard_molality_mol_per_kg=1, solute_molality_ratios=solid["formula"]
        ),
    }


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
    key = ("osmotic_pressure", None)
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
        ("C1", ("osmotic_pressure", None)),
        ("C1", ("saturation_index", "halite")),
    ],
)
def test_asl_jacobian_and_hessian(case_id: str, key: tuple[str, str | None]) -> None:
    options = halite_declaration() if key[0] == "saturation_index" else {}
    packet = "held-2014-strategy2/1" if options else None
    m = case(case_id, "kg/s", {key: None}, packet, **options)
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
            h = 0.03 if key[0] == "osmotic_pressure" else 1e-3  # K
        elif var is m.P:
            # The common -log(P) terms cancel from SI and water activity. A
            # larger step resolves the remaining pressure curvature at 1 bar.
            h = 0.2 if key[0] in ("osmotic_pressure", "saturation_index") else 1e-4  # bar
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
        ({"mode": "equilibrium"}, NotImplementedError, "S6a"),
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
            outputs={("osmotic_pressure", None): None},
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
    m.obj = p.Objective(expr=m.b.outputs["osmotic_pressure", None])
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
