"""Conserved-package system and phase energy balances, consumer audit and exact Hessians.

``tests/data/mea`` holds, byte for byte, three Engine ``v0.2.2`` (commit 76feff4e) files:
``engine/data/reference/mea-nominally-unloaded/{parameters,request}.json`` and
``engine/data/reference/mea-zero-inventory/ideal-calorics.json``. ``mea_reference``
transcribes ``engine/tests/native_inputs.py::nominally_unloaded_mea`` and
``engine/tests/equilibrium/test_asl_equilibrium_record.py::reference_mea`` at that commit:
the L+V reactive MEA record whose system enthalpy at R_Q0 is the Engine anchor H_ANCHOR.
"""

import hashlib
import json
import math
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pyomo.environ as pe  # type: ignore[import-untyped]
import pytest
from carbonation_inputs import carbonation_model
from epcsaft import (
    IdealCorrelation,
    IdealInterval,
    IdealPolynomial,
    IdealShomate,
    Mixture,
    Parameters,
    ThermochemistryRecord,
)
from epcsaft import equilibrium as eq
from epcsaft.idaes import PropertyExternalFunction, asl_library
from epcsaft.pynumero import EquilibriumPyomoNLP
from idaes.core import FlowsheetBlock  # type: ignore[import-untyped]
from idaes.core.util import scaling as iscale  # type: ignore[import-untyped]
from idaes.core.util.model_statistics import degrees_of_freedom  # type: ignore[import-untyped]
from idaes.models.unit_models import Heater, HeatExchanger, Separator  # type: ignore[import-untyped]
from idaes.models.unit_models.separator import EnergySplittingType, SplittingType  # type: ignore[import-untyped]
from pyomo.contrib.pynumero.interfaces.pyomo_nlp import PyomoNLP  # type: ignore[import-untyped]
from pyomo.util.check_units import assert_units_consistent  # type: ignore[import-untyped]
from released_units import FLASH
from test_conserved_properties import vlse
from test_solver import _assert_same_engine

from epcsaft_pse import (
    ConservedEquilibriumParameterBlock,
    EnthalpyBasisError,
    carbonation_sle,
    check_enthalpy_consumers,
    get_coupled_cyipopt_solver,
)
from epcsaft_pse._capabilities import supports_phase_enthalpy
from epcsaft_pse.examples._salt_inputs import CL, NA, halite_declaration
from epcsaft_pse.examples.crystallizer import _halite_energy_balance

DATA = Path(__file__).parent / "data" / "mea"
SHA256 = {
    "parameters.json": "931ed38d53b889f608e4de5d36dd4208234c4da98731184a7bc488ff01d02610",
    "request.json": "bc8a03e13efab9a9675a63121c12538dbb9f42a18dbe4ddc7fe6742b6ab6da61",
    "ideal-calorics.json": "c94d504e68c6dc6e85d3d950cc51422499846729b1a06994b362040be991924a",
}
MEA = (
    "carbon-dioxide", "monoethanolamine", "water", "protonated-monoethanolamine", "carbamate-anion",
    "bicarbonate-anion", "carbonate-anion", "hydronium-cation", "hydroxide-anion",
)
CO2, AMINE, WATER, AMINEH, CARBAMATE, HCO3, CO3, H3O, OH = MEA
# q = (T, P, u_CO2, u_MEA, u_water) and the direct native SystemEnthalpy there (Engine test E1, H_ANCHOR).
R_Q0 = (353.15, 45000.0, 0.358, 1.0, 7.929776437398854)
H_ANCHOR = float.fromhex("-0x1.28afb4ecf2405p+21")  # -2430454.6156964325 J
# Conserved inventories of R1-R5, each reading 1 on its own feed species: carbon (CO2 basis), amine, and
# the water equivalent (H2O + H3O+ + OH- + HCO3- + CO3--).
INVENTORIES = {
    "CO2": {CO2: 1, CARBAMATE: 1, HCO3: 1, CO3: 1},
    "MEA": {AMINE: 1, AMINEH: 1, CARBAMATE: 1},
    "H2O": {WATER: 1, H3O: 1, OH: 1, HCO3: 1, CO3: 1},
}
# The li_bicarbonate HeatExchanger duty (W) of test_heat_exchanger_on_liquid_states on main 6e979a5.
ECONOMIZER_DUTY = 31366.00301665688
needs_phase_outlet_map = pytest.mark.xfail(
    not FLASH,
    strict=True,
    raises=ValueError,
    reason="IDAES 2.13.0 Flash has no phase_outlet_map; the pinned ebea0f54 job runs this",
)


@cache
def mea_reference() -> tuple[Mixture, Any]:
    """The Engine reference MEA model with its ideal calorics, and target(q, x), the declared L+V problem at q."""
    request = json.loads((DATA / "request.json").read_text())
    system = request["reaction_system"]
    mapping = json.loads((DATA / "parameters.json").read_text())
    mapping["topology"].setdefault("no_cross_association", []).append({
        "component_id_a": CO2, "component_id_b": AMINE,
        "provenance": {"source_id": mapping["document_id"], "locator": "parameters.json: no CO2/MEA edge"},
    })
    for family in mapping["model_families"]:
        if family["kind"] == "electrolyte":
            family.update(c_shell=1.0, c_dielectric=1.0)
    calorics = json.loads((DATA / "ideal-calorics.json").read_text())
    p0, components = calorics["reference_pressure_pa"], calorics["components"]
    intervals: list[list[IdealInterval]] = [[] for _ in MEA]
    for name in (CO2, WATER):
        lower, upper = components[name]["range_k"]
        form = IdealShomate(tuple(components[name]["coefficients"]), components[name]["formation_enthalpy_j_per_mol"])
        intervals[MEA.index(name)] = [IdealInterval(lower, upper, True, True, IdealCorrelation(form, p0))]
    amine = components[AMINE]  # Cp(T) re-centred on the h = s = 0 anchor
    centre = amine["enthalpy_entropy_anchor_k"]
    shifted = [
        sum(a * math.comb(j, k) * centre ** (j - k) for j, a in enumerate(amine["coefficients"]) if j >= k)
        for k in range(4)
    ]
    lower, upper = amine["range_k"]
    intervals[1] = [IdealInterval(lower, upper, True, True, IdealCorrelation(IdealPolynomial(shifted, centre, 0.0, 0.0), p0))]
    model = Mixture(Parameters.from_mapping(mapping), thermochemistry=ThermochemistryRecord(p0, intervals))
    keys = ("a", "b", "c", "d", "reference_temperature", "temperature_min", "temperature_max", "standard_state_id")
    reactions = [
        eq.Reaction(
            dict(zip(MEA, r["stoichiometry"], strict=True)),
            name=r["reaction_id"],
            correlation=eq.ReactionLogPolynomial(*(r["engine_correlation"][k] for k in keys)),
            reference=eq.ReactionReference(
                getattr(eq.ReferenceSourceBasis, r["engine_reference"]["source_basis"]),
                reference_pressure_pa=r["engine_reference"]["reference_pressure_pa"],
            ),
        )
        for r in system["engine_reactions"]
    ]
    ratios = dict(zip(MEA[:2] + MEA[3:], (0.125, 0.125, 0.625, 0.25, 0.125, 0.125, 0.125, 0.125), strict=True))
    reference = eq.NeutralReference(solvent=WATER, solute_molality_ratios=ratios, standard_molality_mol_per_kg=1.0)

    def target(q: Any, liquid: Any, vapor: Any) -> eq.Problem:
        return eq.Problem(
            T=q[0], P=q[1], row_tolerance=1e-10, topology_declared=True, reactions=reactions,
            neutral_reference=reference,
            feed=eq.Amounts(dict(zip(MEA, (*q[2:], *[0.0] * 6), strict=True))),
            phases=[
                eq.Phase("L", kind="liquid", support=MEA, amount=eq.Free(), composition_guess=list(liquid)),
                eq.Phase("V", kind="vapor", support=MEA[:3], amount=eq.Free(), composition_guess=list(vapor)),
            ],
        )

    guess = request["continuation"]["state"]["phases"][0]["mole_fractions"]
    x = eq.solve_equilibrium(model, target(R_Q0, guess, (0.01, 0.002, 0.988))).mole_fractions
    C = len(MEA)
    return model, lambda q: target(q, x[:C], x[C:C + 3])  # both phases guess the anchor's solution


def mea_options() -> dict[str, Any]:
    model, target = mea_reference()
    return {
        "model": model,
        "problem": target(R_Q0),
        "inventories": INVENTORIES,
        "engine_controls": tuple(INVENTORIES),
        "feed_matrix": {j: [float(j == s) for s in (CO2, AMINE, WATER)] for j in MEA},
        "phases": {"L": "Liq", "V": "Vap"},
        "identity_component": AMINE,
        "minimum_gap": 0.01,
        "continuation": eq.Continuation(initial_step=0.25, minimum_step=1e-3, max_steps=64, max_retries_per_step=8),
        "enthalpy": "system",
    }


def flowsheet(**options: Any) -> Any:
    m = pe.ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.params = ConservedEquilibriumParameterBlock(**options)
    return m


def direct_enthalpy(T: float) -> float:
    """H_sys at (T, R_Q0 pressure and feed) from solve_equilibrium and solved_state_actions, not the ASL callback."""
    model, target = mea_reference()
    problem = target((T, *R_Q0[1:]))
    central = eq.solve_equilibrium(model, problem)
    assert central.success, central.message
    request = eq.SolvedStateActionRequest(
        [eq.SolvedStateObservable(eq.SolvedStateObservableKind.SystemEnthalpy)],
        [eq.SolvedStateActionDirection(0.0, 0.0, [0.0] * len(MEA), [0.0] * len(model.active_parameter_values))],
    )
    (result,) = eq.solved_state_actions(eq.compile_problem(model, problem), central, request).results
    assert result.value is not None
    return float(result.value)


def feed(port: Any, T: float) -> None:
    """Fix an inlet port (or a state block's state variables) at the R_Q0 feed, T and pressure."""
    for k, n in zip(INVENTORIES, R_Q0[2:], strict=True):
        port.flow_mol_comp[0, k].fix(n)
    port.temperature[0].fix(T)
    port.pressure[0].fix(R_Q0[1])


def test_vendored_mea_inputs_match_engine_v022() -> None:
    for name, digest in SHA256.items():
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == digest, name


def test_mea_record_reproduces_the_engine_anchor() -> None:
    m = flowsheet(**mea_options())
    params = m.fs.params
    callback = PropertyExternalFunction(library=str(asl_library()), function="epcsaft_equilibrium_system_enthalpy")
    got = callback.evaluate([*R_Q0, *params.config.model.active_parameter_values, params.record])
    assert got == pytest.approx(H_ANCHOR, rel=1e-10, abs=0.0)
    assert direct_enthalpy(R_Q0[0]) == pytest.approx(H_ANCHOR, rel=1e-10, abs=0.0)


@pytest.mark.parametrize("enthalpy", ["system", "phase"])
def test_heater_duty_is_the_direct_system_enthalpy_change(enthalpy: str) -> None:
    T_out = 353.65
    options = mea_options() | {"enthalpy": enthalpy}
    if enthalpy == "phase" and not supports_phase_enthalpy():
        with pytest.raises(EnthalpyBasisError, match="requires Engine v10"):
            flowsheet(**options)
        return
    m = flowsheet(**options)
    m.fs.heater = Heater(property_package=m.fs.params, has_phase_equilibrium=True)
    feed(m.fs.heater.inlet, R_Q0[0])
    m.fs.heater.outlet.temperature[0].fix(T_out)
    assert degrees_of_freedom(m) == 0
    m.fs.heater.initialize()
    result = pe.SolverFactory("ipopt").solve(m, options={"tol": 1e-10})
    pe.assert_optimal_termination(result)
    expected = direct_enthalpy(T_out) - direct_enthalpy(R_Q0[0])
    assert pe.value(m.fs.heater.heat_duty[0]) == pytest.approx(expected, rel=1e-8, abs=0.0)
    cv = m.fs.heater.control_volume
    if enthalpy == "system":
        assert pe.value(cv.properties_in[0].enth_flow) == pytest.approx(H_ANCHOR, rel=1e-10)
    else:
        model, target = mea_reference()
        for state in (cv.properties_in[0], cv.properties_out[0]):
            assert state.component("system_enthalpy") is None
            assert state.component("enth_flow") is None
            with pytest.raises(EnthalpyBasisError, match="enth_mol_phase"):
                _ = state.enth_mol_phase
            result = eq.solve_equilibrium(model, target((state.temperature.value, *R_Q0[1:])))
            assert result.success, result.message
            for i, p in enumerate(("Liq", "Vap")):
                direct = eq.derivative(model, result, ("PhaseEnthalpy", i), "temperature_k")
                assert direct.value is not None, direct.diagnostic_message
                assert pe.value(state.enth_flow_phase[p]) == pytest.approx(direct.value, rel=1e-8)
    check_enthalpy_consumers(m)
    assert_units_consistent(m)


def solve_with_exact_hessian(m: Any) -> None:
    # A nonzero multiplier on every row exercises the equilibrium curvature even at feasibility.
    m.objective = pe.Objective(expr=0)
    split = EquilibriumPyomoNLP(m)
    ordinary = PyomoNLP(m)
    asl = split._asl
    assert len({id(asl.eval_g.__self__), id(asl.eval_jac_g.__self__), id(asl._exact)}) == 3
    duals = np.ones(split.n_constraints())
    split.set_duals(duals)
    ordinary.set_duals(duals)
    with patch.object(asl._exact, "eval_hes_lag", wraps=asl._exact.eval_hes_lag) as hessian:
        split.evaluate_objective()
        split.evaluate_grad_objective()
        split.evaluate_constraints()
        split.evaluate_jacobian()
        hessian.assert_not_called()
        actual = split.evaluate_hessian_lag().toarray()
        hessian.assert_called_once()
    assert np.any(actual)
    _assert_same_engine(actual, ordinary.evaluate_hessian_lag().toarray())
    solver = get_coupled_cyipopt_solver(m, tol=1e-10, constr_viol_tol=1e-10)
    assert solver.options.get("hessian_approximation", "exact") == "exact"
    result, nlp = solver.solve(m, return_nlp=True)
    pe.assert_optimal_termination(result)
    assert isinstance(nlp, EquilibriumPyomoNLP)


def test_conserved_system_enthalpy_uses_split_exact_hessian() -> None:
    m = flowsheet(**mea_options())
    m.fs.heater = heater = Heater(property_package=m.fs.params, has_phase_equilibrium=True)
    feed(heater.inlet, R_Q0[0])
    heater.heat_duty.fix(direct_enthalpy(353.65) - H_ANCHOR)
    assert degrees_of_freedom(m) == 0
    cv = heater.control_volume
    cv.properties_in.initialize()
    cv.properties_out.initialize()
    # Ipopt also checks unscaled residuals. At 2.43 MW one double-precision step exceeds 1e-10 W.
    for row in (cv.properties_in[0]._enthalpy_row, cv.properties_out[0]._enthalpy_row, cv.enthalpy_balances[0]):
        iscale.constraint_scaling_transform(row, 1 / abs(H_ANCHOR))
        iscale.unset_scaling_factor(row)
    solve_with_exact_hessian(m)
    assert pe.value(heater.outlet.temperature[0]) == pytest.approx(353.65, abs=1e-8)


@needs_phase_outlet_map
def test_pinned_ideal_separation_flash_passes_the_audit() -> None:
    from idaes.models.unit_models import Flash  # type: ignore[import-untyped]

    m = flowsheet(**mea_options())
    m.fs.flash = Flash(
        property_package=m.fs.params,
        phase_outlet_map={"Liq": "liq_outlet", "Vap": "vap_outlet"},
        ideal_separation=True,
    )
    for port in (m.fs.flash.liq_outlet, m.fs.flash.vap_outlet):
        assert "enth_flow" not in port.vars
    feed(m.fs.flash.inlet, R_Q0[0])
    m.fs.flash.heat_duty.fix(0)
    m.fs.flash.deltaP.fix(0)
    assert degrees_of_freedom(m) == 0
    check_enthalpy_consumers(m)
    m.fs.flash.initialize()
    pe.assert_optimal_termination(pe.SolverFactory("ipopt").solve(m, options={"tol": 1e-10}))
    # Adiabatic at an equilibrium inlet: the outlet stays at T_in and the two ports partition the inventories.
    assert pe.value(m.fs.flash.control_volume.properties_out[0].temperature) == pytest.approx(R_Q0[0], abs=1e-8)
    for k, n in zip(INVENTORIES, R_Q0[2:], strict=True):
        split = sum(pe.value(port.flow_mol_comp[0, k]) for port in (m.fs.flash.liq_outlet, m.fs.flash.vap_outlet))
        assert split == pytest.approx(n, rel=1e-10)


def test_enthalpy_split_and_molar_enthalpy_consumers_are_refused() -> None:
    m = flowsheet(**mea_options())
    m.fs.split = Separator(
        property_package=m.fs.params,
        outlet_list=["a", "b"],
        split_basis=SplittingType.totalFlow,
        energy_split_basis=EnergySplittingType.enthalpy_split,
    )
    with pytest.raises(EnthalpyBasisError, match="molar_enthalpy_splitting_eqn"):
        check_enthalpy_consumers(m)
    feed(m.fs.split.inlet, R_Q0[0])
    with pytest.raises(EnthalpyBasisError, match="molar_enthalpy_splitting_eqn"):
        m.fs.split.mixed_state.initialize()
    with pytest.raises(EnthalpyBasisError, match="enth_mol"):
        m.fs.equal = Separator(
            property_package=m.fs.params,
            outlet_list=["a", "b"],
            energy_split_basis=EnergySplittingType.equal_molar_enthalpy,
        )
    state = m.fs.split.mixed_state[0]
    for missing in ("enth_mol", "enth_mol_phase", "enth_flow_phase"):
        assert state.is_property_constructed(missing) is False
        assert hasattr(state, missing) is False
        assert getattr(state, missing, None) is None
        with pytest.raises(EnthalpyBasisError, match=missing):
            getattr(state, missing)


@pytest.mark.parametrize("package", ["li_bicarbonate", "carbonation"])
@pytest.mark.parametrize("enthalpy", ["system", "phase"])
def test_records_without_thermochemistry_refuse_the_option(package: str, enthalpy: str) -> None:
    if package == "li_bicarbonate":
        options = vlse(293.15, 5e5)
    else:
        options = carbonation_sle(*carbonation_model(), temperature=343.15)
        if enthalpy == "phase" and supports_phase_enthalpy():
            options["candidate_solids"] = True
    reason = "requires Engine v10" if enthalpy == "phase" and not supports_phase_enthalpy() else "missing_thermochemistry"
    with pytest.raises(EnthalpyBasisError, match=reason):
        flowsheet(**options, enthalpy=enthalpy)


def test_phase_enthalpy_refuses_the_saturation_guard() -> None:
    options = carbonation_sle(*carbonation_model(), temperature=343.15)
    if not supports_phase_enthalpy():
        with pytest.raises(EnthalpyBasisError, match="requires Engine v10"):
            flowsheet(**options, enthalpy="phase")
        return
    with pytest.raises(ValueError, match="candidate_solids=True"):
        flowsheet(**options, enthalpy="phase")


def test_halite_enthalpy_on_a_water_basis_with_and_without_precipitation() -> None:
    reference = pe.ConcreteModel()
    _halite_energy_balance(reference)
    cfg = reference.halite.config
    mw = cfg.model.parameters.molar_masses[0]
    options = {
        "model": cfg.model,
        "problem": replace(cfg.problem, T=330, P=11000, **halite_declaration(version=2, calorics=True)),
        "inventories": {"W": {WATER: 1}, "Na": {NA: 1, "halite": 1}},
        "engine_controls": ("W", "Na"),
        "feed_matrix": {WATER: [1, 0], NA: [0, 1], CL: [0, 1]},
        "phases": {"brine": "Liq", "halite": "Sol"},
        "water_basis": ("W", mw), "candidate_solids": True, "enthalpy": "phase",
    }
    if not supports_phase_enthalpy():
        with pytest.raises(EnthalpyBasisError, match="requires Engine v10"):
            flowsheet(**options)
        return
    m = flowsheet(**options)
    params = m.fs.params
    m.fs.split = params.build_state_block([0], has_phase_equilibrium=True, defined_state=True)
    m.fs.total = params.build_state_block([0], has_phase_equilibrium=False, defined_state=True)
    split, total = m.fs.split[0], m.fs.total[0]
    with pytest.raises(EnthalpyBasisError, match="enth_flow_phase"):
        _ = total.enth_flow_phase
    assert total.flow_mol_comp["W"].lb > 0
    for salt in (8.0, 1.0):
        for state in (split, total):
            state.flow_mol_comp["W"].fix(0.7 / mw)  # 0.7 kg water/s exercises the flow conversion
            state.flow_mol_comp["Na"].fix(0.7 * salt)
            state.initialize_state()
        assert split.audit()["cold"]["status"] == "same"
        assert (pe.value(split.enth_flow_phase["Sol"]) != 0) == (salt == 8.0)
        assert pe.value(sum(split.enth_flow_phase.values())) == pytest.approx(total.enth_flow.value, rel=1e-12)
    check_enthalpy_consumers(m)
    assert_units_consistent(m)


def test_li_bicarbonate_economizer_duty_is_unchanged() -> None:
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
    hx.initialize()
    pe.assert_optimal_termination(pe.SolverFactory("ipopt").solve(m, options={"tol": 1e-10}))
    assert pe.value(hx.heat_duty[0]) == pytest.approx(ECONOMIZER_DUTY, rel=1e-12, abs=0.0)
