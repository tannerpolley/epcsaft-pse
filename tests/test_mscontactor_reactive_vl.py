"""P8 reactive vapor-liquid MSContactor stage energy on the Engine's single SystemEnthalpy basis.

Uses the vendored Engine v0.2.2 MEA reactive L+V record at 45,000 Pa and the independent
declared-topology native fixed-TP and fixed-PH reference (tannerpolley/epcsaft#476 comment
7668284064). This tests the declared L+V adapter topology only: unrestricted stability finds a
descending second-liquid trial at ~98.9 wt% unloaded-basis MEA outside the 30 wt% qualification,
and provider-source DomainWarnings are preserved. It does not claim unrestricted stability or
qualify the reactive two-liquid fixture in test_mscontactor_reactive_ll.
"""

import json
import math
import warnings
from dataclasses import replace
from typing import Any

import numpy as np
import pyomo.environ as p  # type: ignore[import-untyped]
import pytest
from epcsaft import (
    GAS_CONSTANT_J_PER_MOL_K,
    IdealCorrelation,
    IdealInterval,
    IdealPolynomial,
    IdealShomate,
    Mixture,
    ThermochemistryRecord,
)
from epcsaft import equilibrium as eq
from epcsaft.eos import property_asl_record
from equilibrium_cases import liquids, reacting
from idaes.core import FlowDirection, FlowsheetBlock, MaterialFlowBasis  # type: ignore[import-untyped]
from idaes.core.util import scaling as iscale  # type: ignore[import-untyped]
from idaes.models.unit_models import MSContactor  # type: ignore[import-untyped]
from pyomo.core.expr.numeric_expr import ExternalFunctionExpression  # type: ignore[import-untyped]
from pyomo.core.expr.visitor import identify_components, identify_variables  # type: ignore[import-untyped]
from test_conserved_energy import (
    AMINE,
    AMINEH,
    CARBAMATE,
    CO2,
    CO3,
    DATA,
    H_ANCHOR,
    HCO3,
    INVENTORIES,
    MEA,
    OH,
    R_Q0,
    WATER,
    mea_reference,
    test_vendored_mea_inputs_match_engine_v022,
)
from test_mscontactor_flows import (
    FluidStreamParameters,
    _assert_amount_parity,
    _assert_square_full_rank,
    consistent_mea_masses,
)

from epcsaft_pse import _capabilities as caps
from epcsaft_pse import (
    adapt_mscontactor,
    check_reactive_inlets,
    get_coupled_cyipopt_solver,
)
from epcsaft_pse._contactor.energy import _subset_thermochemistry

u = p.units
T_LIQ_IN = 345.15
T_VAP_IN = 350.15
P_STAGE = R_Q0[1]  # 45,000.0 Pa
VAP_CONTROLS: tuple[float, float, float] = (0.058, 0.001, 0.129776437398854)
LIQ_CONTROLS: tuple[float, float, float] = (
    R_Q0[2] - VAP_CONTROLS[0],
    R_Q0[3] - VAP_CONTROLS[1],
    R_Q0[4] - VAP_CONTROLS[2],
)
CONTINUATION = eq.Continuation(initial_step=0.25, minimum_step=1e-3, max_steps=64, max_retries_per_step=8)


def _amounts(controls: tuple[float, float, float]) -> eq.Amounts:
    return eq.Amounts(dict(zip(MEA[:3], controls, strict=True)))


def _direct_system_enthalpy(model: Mixture, problem: eq.Problem, state: eq.EquilibriumResult) -> float:
    direction = eq.SolvedStateActionDirection(
        0.0, 0.0, [0.0] * len(MEA), [0.0] * len(model.active_parameter_values)
    )
    request = eq.SolvedStateActionRequest(
        [eq.SolvedStateObservable(eq.SolvedStateObservableKind.SystemEnthalpy)],
        [direction],
    )
    (result,) = eq.solved_state_actions(eq.compile_problem(model, problem), state, request).results
    assert result.status == eq.SolvedStateActionStatus.Available and result.value is not None
    return float(result.value)


def _species_moles(state: eq.EquilibriumResult) -> list[float]:
    return [
        math.fsum(
            phase_moles * state.mole_fractions[j * len(MEA) + i]
            for j, phase_moles in enumerate(state.amounts)
        )
        for i in range(len(MEA))
    ]


def _bound_co2(moles: list[float]) -> float:
    return math.fsum(moles[MEA.index(sp)] for sp in (CARBAMATE, HCO3, CO3))


def _double_count_extra_heat(stage_problem: eq.Problem, temperature: float, delta_species: list[float]) -> float:
    """Negative-control reaction heat Σ_r ξ_r ΔH_r(T) from source ln K(T) laws (S4c-2 / p8_probe.py)."""
    # Unique full-rank stoichiometric pivots of R1-R5 on OH-, CO2, CO3--, CARBAMATE, AMINEH.
    extents = (
        delta_species[8],
        -delta_species[0],
        delta_species[6],
        -delta_species[4],
        -delta_species[3],
    )
    dhs: list[float] = []
    for reaction in stage_problem.reactions:
        c = reaction.correlation
        assert c is not None
        dhs.append(
            GAS_CONSTANT_J_PER_MOL_K
            * (-c.b + c.c * temperature + c.d * temperature**2 - 2.0 * c.e / temperature + 2.0 * c.f * temperature**3)
        )
    return math.fsum(xi * dh for xi, dh in zip(extents, dhs, strict=True))


def _solve_energy(m: Any) -> None:
    result = get_coupled_cyipopt_solver(m, tol=1e-12, constr_viol_tol=1e-8).solve(m)
    assert result.solver.termination_condition == p.TerminationCondition.optimal, result.solver


def _mol_rate(state: Any, comp: str, basis: Any, mw: dict[str, float]) -> float:
    val = float(p.value(state.flow[comp]))
    return val if basis == MaterialFlowBasis.molar else val / mw[comp]


def _mass_rate(state: Any, comp: str, basis: Any, mw: dict[str, float]) -> float:
    val = float(p.value(state.flow[comp]))
    return val * mw[comp] if basis == MaterialFlowBasis.molar else val


def _build_single_stage_mea(
    *,
    flow_basis: Any = MaterialFlowBasis.molar,
    speciated_liquid_inlet: bool = True,
    water_mw_override: float | None = None,
    liquid_inlet_T: float = T_LIQ_IN,
    vapor_inlet_T: float = T_VAP_IN,
    liquid_controls: tuple[float, float, float] = LIQ_CONTROLS,
    vapor_controls: tuple[float, float, float] = VAP_CONTROLS,
) -> tuple[Mixture, eq.Problem, Any, Any, dict[str, float], list[float], list[float], float, float]:
    model, target = mea_reference()
    stage_prob = target(R_Q0)
    is_mass = flow_basis == MaterialFlowBasis.mass
    mw = (
        (consistent_mea_masses(water_mw_override) if water_mw_override is not None else consistent_mea_masses())
        if is_mass
        else dict(zip(MEA, model.parameters.molar_masses, strict=True))
    )

    liq_prob = replace(stage_prob, T=liquid_inlet_T, feed=_amounts(liquid_controls), phases=stage_prob.phases[:1])
    vap_phase = replace(
        stage_prob.phases[1],  # type: ignore[index]
        composition_guess=[n / sum(vapor_controls) for n in vapor_controls],
    )
    vap_prob = replace(
        stage_prob,
        T=vapor_inlet_T,
        feed=_amounts(vapor_controls),
        phases=[vap_phase],
        reactions=[],
        neutral_reference=None,
    )
    lin = eq.solve_equilibrium(model, liq_prob)
    vin = eq.solve_equilibrium(model, vap_prob)
    assert lin.success and lin.phase_count == 1, lin.message
    assert vin.success and vin.phase_count == 1, vin.message
    hl = _direct_system_enthalpy(model, liq_prob, lin)
    hv = _direct_system_enthalpy(model, vap_prob, vin)
    nl = _species_moles(lin)
    nv = _species_moles(vin)

    anchor = eq.solve_equilibrium(model, stage_prob)
    assert anchor.success and anchor.phase_count == 2

    use_mw_table = flow_basis == MaterialFlowBasis.mass and water_mw_override is not None
    m = p.ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.liq_params = FluidStreamParameters(
        phase="Liq",
        phase_kind="liquid",
        flow_basis=flow_basis,
        components=MEA,
        mw_data=mw if use_mw_table else None,
    )
    m.fs.vap_params = FluidStreamParameters(
        phase="Vap",
        phase_kind="vapor",
        flow_basis=flow_basis,
        components=MEA[:3],
        mw_data={k: mw[k] for k in MEA[:3]} if use_mw_table else None,
    )
    m.fs.unit = unit = MSContactor(
        number_of_finite_elements=1,
        streams={
            "liquid": {
                "property_package": m.fs.liq_params,
                "has_energy_balance": False,
                "has_pressure_balance": True,
                "flow_direction": FlowDirection.forward,
            },
            "vapor": {
                "property_package": m.fs.vap_params,
                "has_energy_balance": False,
                "has_pressure_balance": False,
                "flow_direction": FlowDirection.backward,
            },
        },
    )

    liq_feed_mol = (
        dict(zip(MEA, nl, strict=True))
        if speciated_liquid_inlet
        else dict(zip(MEA[:3], liquid_controls, strict=True))
    )
    vap_feed_mol = dict(zip(MEA[:3], vapor_controls, strict=True))
    for s, feed_dict, t_in, p_idx in (
        ("liquid", liq_feed_mol, liquid_inlet_T, 0),
        ("vapor", vap_feed_mol, vapor_inlet_T, 1),
    ):
        inlet = getattr(unit, s + "_inlet_state")[0]
        inlet.temperature.fix(t_in)
        inlet.pressure.fix(P_STAGE)
        out = getattr(unit, s)[0, 1]
        x_anchor = anchor.phase_mole_fractions(p_idx)
        for j in getattr(unit, s).component_list:
            scale = 1.0 if flow_basis == MaterialFlowBasis.molar else mw[j]
            inlet.flow[j].fix(feed_dict.get(j, 0.0) * scale)
            out.flow[j].set_value(anchor.amounts[p_idx] * x_anchor[MEA.index(j)] * scale)

    adapter = adapt_mscontactor(
        unit,
        model=model,
        problem=stage_prob,
        temperature=R_Q0[0],
        counter_ion=OH,
        identity_component=AMINE,
        minimum_gap=0.01,
        continuation=CONTINUATION,
        engine_phases={"liquid": "L", "vapor": "V"},
        molar_masses=mw if is_mass else None,
        energy=True,
    )
    return model, stage_prob, m, adapter, mw, nl, nv, hl, hv


def test_mea_anchor_and_declared_topology_stability_limit() -> None:
    """Verify vendored Engine 0.2.2 SHA-256 provenance, 353.15 K anchor hold, preserved warnings, and stability witness."""
    test_vendored_mea_inputs_match_engine_v022()
    model, target = mea_reference()
    stage_prob = target(R_Q0)
    anchor = eq.solve_equilibrium(model, stage_prob)
    assert anchor.success and anchor.phase_count == 2
    assert _direct_system_enthalpy(model, stage_prob, anchor) == pytest.approx(H_ANCHOR, rel=1e-10, abs=0.0)

    # Equilibrium split at 353.15 K fed back adiabatically holds 353.15 K with zero duty.
    n_l_eq = [anchor.amounts[0] * x for x in anchor.phase_mole_fractions(0)]
    n_v_eq = [anchor.amounts[1] * x for x in anchor.phase_mole_fractions(1)][:3]
    u_l_eq = tuple(
        math.fsum(n_l_eq[MEA.index(sp)] * coeff for sp, coeff in INVENTORIES[k].items())
        for k in ("CO2", "MEA", "H2O")
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, _, m, adapter, _, _, _, hl, hv = _build_single_stage_mea(
            liquid_inlet_T=R_Q0[0],
            vapor_inlet_T=R_Q0[0],
            liquid_controls=u_l_eq,  # type: ignore[arg-type]
            vapor_controls=(n_v_eq[0], n_v_eq[1], n_v_eq[2]),
        )
        _solve_energy(m)
        audit = adapter.audit()[0, 1]

    domain_msgs = [str(w.message) for w in caught if w.category.__name__ == "DomainWarning"]
    assert any("mea-provider-source-qualified-313-15-k" in msg for msg in domain_msgs)

    assert math.fsum([hl, hv]) == pytest.approx(H_ANCHOR, rel=1e-10, abs=0.0)
    assert float(p.value(m.fs.unit.liquid[0, 1].temperature)) == pytest.approx(R_Q0[0], abs=1e-8)
    assert float(p.value(adapter.stages[0, 1].heat_duty)) == 0.0
    _assert_square_full_rank(m)
    assert audit["cold"]["status"] == "same" and audit["charge"]["status"] == "passed"
    assert all(c["status"] == "same" for c in audit["conserved_outlets"].values())
    # Declared L+V topology only: unrestricted stability finds the descending ~98.9 wt% unloaded-MEA second liquid.
    assert audit["stability"]["status"] == "witness found"
    assert "descending split" in audit["stability"]["message"]

    # Extensive 10x anchor scale (|H_sys| ~ 2.43e7 W, raw sub-ppm enthalpy roundoff > 1e-8 W on all BLAS stacks)
    # and an off-anchor temperature start both converge optimal without relaxing tol=1e-12 or constr_viol_tol=1e-8.
    _, _, m_10x, ad_10x, _, _, _, hl_10x, hv_10x = _build_single_stage_mea(
        liquid_inlet_T=R_Q0[0],
        vapor_inlet_T=R_Q0[0],
        liquid_controls=(10.0 * u_l_eq[0], 10.0 * u_l_eq[1], 10.0 * u_l_eq[2]),
        vapor_controls=(10.0 * n_v_eq[0], 10.0 * n_v_eq[1], 10.0 * n_v_eq[2]),
    )
    _solve_energy(m_10x)
    assert float(p.value(m_10x.fs.unit.liquid[0, 1].temperature)) == pytest.approx(R_Q0[0], abs=1e-8)
    assert float(p.value(ad_10x.stages[0, 1].system_enthalpy)) == pytest.approx(
        math.fsum([hl_10x, hv_10x]), rel=1e-10, abs=0.0
    )
    m_10x.fs.unit.liquid[0, 1].temperature.set_value(R_Q0[0] + 0.5)
    m_10x.fs.unit.vapor[0, 1].temperature.set_value(R_Q0[0] + 0.5)
    _solve_energy(m_10x)
    assert float(p.value(m_10x.fs.unit.liquid[0, 1].temperature)) == pytest.approx(R_Q0[0], abs=1e-8)
    _assert_square_full_rank(m_10x)


@pytest.mark.parametrize(
    ("flow_basis", "speciated_inlet", "water_mw"),
    [
        (MaterialFlowBasis.molar, True, None),
        (MaterialFlowBasis.molar, False, None),
        (MaterialFlowBasis.mass, True, None),
        (MaterialFlowBasis.mass, False, 0.018),
    ],
)
def test_distinct_inlet_isothermal_duty_and_adiabatic_temperature_match_direct_tp_ph(
    flow_basis: Any,
    speciated_inlet: bool,
    water_mw: float | None,
) -> None:
    """Verify Q = +23,398.990639 J (1 s) and T_ad = 352.601398 K against direct native fixed-TP and fixed-PH."""
    model, stage_prob, m_iso, ad_iso, mw, nl, nv, hl, hv = _build_single_stage_mea(
        flow_basis=flow_basis,
        speciated_liquid_inlet=speciated_inlet,
        water_mw_override=water_mw,
    )
    assert hl == pytest.approx(-2399987.533480, rel=1e-11, abs=1e-6)
    assert hv == pytest.approx(-53866.072855, rel=1e-10, abs=1e-6)
    h_in = math.fsum([hl, hv])

    # Independent direct native fixed-TP oracle at 353.15 K.
    tp_direct = eq.solve_equilibrium(model, stage_prob)
    assert tp_direct.success and tp_direct.phase_count == 2
    h_tp = _direct_system_enthalpy(model, stage_prob, tp_direct)
    q_ind = h_tp - h_in
    assert q_ind == pytest.approx(23398.990639, rel=1e-10, abs=1e-6)

    # Independent direct native fixed-PH oracle with T=Free(350.15) and enthalpy_j=h_in (no Python root solver).
    ph_prob = replace(stage_prob, T=eq.Free(350.15), enthalpy_j=h_in)
    ph_direct = eq.solve_equilibrium(model, ph_prob)
    assert ph_direct.success and ph_direct.phase_count == 2 and ph_direct.temperature is not None
    ph_temp = float(ph_direct.temperature)
    h_ph = _direct_system_enthalpy(model, ph_prob, ph_direct)
    assert abs(h_ph - h_in) <= 1e-8 * abs(h_in)
    assert ph_temp == pytest.approx(352.601398, abs=1e-6)
    assert ph_direct.amounts[0] == pytest.approx(8.820609, abs=1e-6)
    assert ph_direct.amounts[1] == pytest.approx(0.115430, abs=1e-6)

    # Verify P8 witness thresholds on the case: >= 1e-3 CO2 binding shift and >= 0.5 K adiabatic temperature shift.
    n_tp = _species_moles(tp_direct)
    n_ph = _species_moles(ph_direct)
    delta_tp = [a - l_i - v_i for a, l_i, v_i in zip(n_tp, nl, nv, strict=True)]
    delta_ph = [a - l_i - v_i for a, l_i, v_i in zip(n_ph, nl, nv, strict=True)]
    assert abs(_bound_co2(delta_tp)) / R_Q0[2] >= 1e-3
    assert abs(_bound_co2(delta_ph)) / R_Q0[2] >= 1e-3
    assert abs(ph_temp - R_Q0[0]) >= 0.5

    # Double-count negative control: source-law Σ ξ_r ΔH_r exceeds isothermal tolerance by >= 100x (~1.17e7x).
    extra_iso = _double_count_extra_heat(stage_prob, R_Q0[0], delta_tp)
    extra_ad = _double_count_extra_heat(stage_prob, ph_temp, delta_ph)
    assert extra_iso == pytest.approx(-2743.787142, rel=1e-8, abs=1e-6)
    assert abs(extra_iso) >= 100.0 * (1e-8 * abs(q_ind))
    assert abs(extra_ad) >= 100.0 * (1e-8 * abs(h_in))

    # 1. Isothermal mode: fix stage temperature at 353.15 K and solve for stage.heat_duty.
    m_iso.fs.unit.liquid[0, 1].temperature.fix(R_Q0[0])
    ad_iso.stages[0, 1].heat_duty.unfix()
    _solve_energy(m_iso)
    _assert_square_full_rank(m_iso)
    q_got = float(p.value(ad_iso.stages[0, 1].heat_duty))
    assert q_got == pytest.approx(q_ind, rel=1e-8, abs=0.0)
    assert abs(q_got - (q_ind + extra_iso)) > 1e-1 * abs(q_ind)

    # 2. Adiabatic mode: heat_duty fixed at 0.0 and stage temperature free.
    _, _, m_ad, ad_ad, _, _, _, _, _ = _build_single_stage_mea(
        flow_basis=flow_basis,
        speciated_liquid_inlet=speciated_inlet,
        water_mw_override=water_mw,
    )
    _solve_energy(m_ad)
    n_eq, rnk = _assert_square_full_rank(m_ad)
    assert n_eq == rnk == 26
    t_got = float(p.value(m_ad.fs.unit.liquid[0, 1].temperature))
    assert float(p.value(m_ad.fs.unit.vapor[0, 1].temperature)) == pytest.approx(t_got, abs=1e-12)
    assert abs(t_got - ph_temp) <= 1e-4

    # Verify direct replay, conserved inventories, charge, mass, energy, and unrestricted stability audit on adiabatic solve.
    unit_ad = m_ad.fs.unit
    total_in_mol = sum(R_Q0[2:])
    for p_idx, s in ((0, "liquid"), (1, "vapor")):
        st_out = getattr(unit_ad, s)[0, 1]
        x_exp = ph_direct.phase_mole_fractions(p_idx)
        for j in st_out.component_list:
            expected_mol = ph_direct.amounts[p_idx] * x_exp[MEA.index(j)]
            _assert_amount_parity(_mol_rate(st_out, j, flow_basis, mw), expected_mol, total_in_mol)
    eq_rows = ad_ad.stages[0, 1].equilibrium._equilibrium
    assert eq_rows is not None
    for ion in MEA[3:]:
        assert float(p.value(eq_rows.row(("phase_comp_amount", ("V", ion))))) == 0.0

    solved_species = [
        _mol_rate(unit_ad.liquid[0, 1], cid, flow_basis, mw)
        + (_mol_rate(unit_ad.vapor[0, 1], cid, flow_basis, mw) if cid in unit_ad.vapor.component_list else 0.0)
        for cid in MEA
    ]
    assert abs(_bound_co2([a - l_i - v_i for a, l_i, v_i in zip(solved_species, nl, nv, strict=True)])) / R_Q0[2] >= 1e-3

    for inv_name, inv_map in INVENTORIES.items():
        inc = R_Q0[2 + ("CO2", "MEA", "H2O").index(inv_name)]
        out = math.fsum(coeff * solved_species[MEA.index(sp)] for sp, coeff in inv_map.items())
        assert abs(out - inc) <= 1e-10 * inc

    z_charges = model.parameters.charge_numbers
    liq_flows = [_mol_rate(unit_ad.liquid[0, 1], cid, flow_basis, mw) for cid in MEA]
    q_net = abs(math.fsum(zi * ni for zi, ni in zip(z_charges, liq_flows, strict=True)))
    q_abs = math.fsum(abs(zi) * ni for zi, ni in zip(z_charges, liq_flows, strict=True))
    assert q_net <= 1e-10 * q_abs

    # Mass balance closes to 1e-10 on stoichiometrically exact masses, and matches Σ_r ξ_r ΔM_r on rounded packet masses.
    inlet_species = [
        _mol_rate(unit_ad.liquid_inlet_state[0], cid, flow_basis, mw)
        + (_mol_rate(unit_ad.vapor_inlet_state[0], cid, flow_basis, mw) if cid in unit_ad.vapor.component_list else 0.0)
        for cid in MEA
    ]
    d_n = [a - b for a, b in zip(solved_species, inlet_species, strict=True)]
    ext_stage = (d_n[8], -d_n[0], d_n[6], -d_n[4], -d_n[3])
    dm_stoich = math.fsum(
        xi * math.fsum(coeff * mw[sp] for sp, coeff in rxn.stoichiometry.items())
        for xi, rxn in zip(ext_stage, stage_prob.reactions, strict=True)
    )
    m_in = math.fsum(
        _mass_rate(getattr(unit_ad, s + "_inlet_state")[0], j, flow_basis, mw)
        for s in ("liquid", "vapor")
        for j in getattr(unit_ad, s).component_list
    )
    m_out = math.fsum(
        _mass_rate(getattr(unit_ad, s)[0, 1], j, flow_basis, mw)
        for s in ("liquid", "vapor")
        for j in getattr(unit_ad, s).component_list
    )
    if flow_basis == MaterialFlowBasis.mass:
        assert abs(dm_stoich) <= 1e-15 * m_in
        assert abs(m_out - m_in) <= 1e-10 * m_in
    else:
        assert abs((m_out - m_in) - dm_stoich) <= 1e-10 * m_in

    replay_prob = replace(stage_prob, T=t_got)
    replay_sol = eq.solve_equilibrium(model, replay_prob)
    assert replay_sol.success and replay_sol.phase_count == 2
    h_out_direct = _direct_system_enthalpy(model, replay_prob, replay_sol)
    assert abs(h_in + float(p.value(ad_ad.stages[0, 1].heat_duty)) - h_out_direct) <= 1e-8 * abs(h_out_direct)

    audit = ad_ad.audit()[0, 1]
    assert audit["cold"]["status"] == "same" and audit["charge"]["status"] == "passed"
    assert len(audit["conserved_outlets"]) == 4
    assert all(c["status"] == "same" for c in audit["conserved_outlets"].values())
    assert audit["stability"]["status"] == "witness found"

    # 3. Fixed-duty round-trip and Jacobian rank negative control on one run.
    if flow_basis == MaterialFlowBasis.molar and speciated_inlet:
        ad_ad.stages[0, 1].heat_duty.fix(q_ind)
        _solve_energy(m_ad)
        assert abs(float(p.value(unit_ad.liquid[0, 1].temperature)) - R_Q0[0]) <= 1e-4

        # Negative control: replacing equal_temperature with a duplicate energy_balance drops scaled Jacobian rank by 1.
        eq_t = ad_ad.stages[0, 1].equal_temperature
        saved_expr = eq_t.expr
        saved_sf = iscale.get_scaling_factor(eq_t)
        eq_t.set_value(ad_ad.stages[0, 1].energy_balance.expr)
        iscale.set_scaling_factor(eq_t, iscale.get_scaling_factor(ad_ad.stages[0, 1].energy_balance))
        dup_jac, _ = iscale.get_jacobian(m_ad)
        assert int(np.linalg.matrix_rank(dup_jac.toarray())) == dup_jac.shape[0] - 1
        eq_t.set_value(saved_expr)
        if saved_sf is None:
            ad_ad.stages[0, 1].scaling_factor.pop(eq_t, None)
        else:
            iscale.set_scaling_factor(eq_t, saved_sf)


@pytest.mark.parametrize(
    ("flow_basis", "swap_streams", "derivatives"),
    [
        (MaterialFlowBasis.molar, False, "exact"),
        (MaterialFlowBasis.mass, True, "first_order"),
    ],
)
def test_two_stage_reactive_vl_cascade_with_side_feed_closes_single_enthalpy_basis(
    flow_basis: Any,
    swap_streams: bool,
    derivatives: str,
) -> None:
    """Two-stage countercurrent reactive VL cascade with stage-1 liquid side feed, interstage closure, and swapped streams."""
    model, target = mea_reference()
    stage_prob = target(R_Q0)
    is_mass = flow_basis == MaterialFlowBasis.mass
    mw = consistent_mea_masses() if is_mass else dict(zip(MEA, model.parameters.molar_masses, strict=True))
    anchor = eq.solve_equilibrium(model, stage_prob)
    assert anchor.success and anchor.phase_count == 2

    liq_s = "amine_liq" if swap_streams else "liquid"
    vap_s = "flue_gas" if swap_streams else "vapor"
    stream_order = (vap_s, liq_s) if swap_streams else (liq_s, vap_s)

    t_side = 347.15
    l_in_ctrl = (0.85 * LIQ_CONTROLS[0], 0.85 * LIQ_CONTROLS[1], 0.85 * LIQ_CONTROLS[2])
    l_side_ctrl = (0.15 * LIQ_CONTROLS[0], 0.15 * LIQ_CONTROLS[1], 0.15 * LIQ_CONTROLS[2])

    m = p.ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.lp = FluidStreamParameters(phase="Liq", phase_kind="liquid", flow_basis=flow_basis, components=MEA)
    m.fs.vp = FluidStreamParameters(phase="Vap", phase_kind="vapor", flow_basis=flow_basis, components=MEA[:3])

    streams_cfg: dict[str, dict[str, Any]] = {}
    for s in stream_order:
        is_liq = s == liq_s
        streams_cfg[s] = {
            "property_package": m.fs.lp if is_liq else m.fs.vp,
            "has_energy_balance": False,
            "has_pressure_balance": (not is_liq) if swap_streams else is_liq,
            "flow_direction": FlowDirection.forward if is_liq else FlowDirection.backward,
            "side_streams": [1] if is_liq else None,
        }
    m.fs.unit = unit = MSContactor(number_of_finite_elements=2, streams=streams_cfg)

    def scale_flow(mol_s: float, comp: str) -> float:
        return mol_s if flow_basis == MaterialFlowBasis.molar else mol_s * mw[comp]

    lin = getattr(unit, liq_s + "_inlet_state")[0]
    lin.temperature.fix(T_LIQ_IN)
    lin.pressure.fix(P_STAGE)
    for j in MEA:
        lin.flow[j].fix(scale_flow(dict(zip(MEA[:3], l_in_ctrl, strict=True)).get(j, 0.0), j))

    side = getattr(unit, liq_s + "_side_stream_state")[0, 1]
    side.temperature.fix(t_side)
    if not unit.config.streams[liq_s].has_pressure_balance:
        side.pressure.fix(P_STAGE)
    for j in MEA:
        side.flow[j].fix(scale_flow(dict(zip(MEA[:3], l_side_ctrl, strict=True)).get(j, 0.0), j))

    vin = getattr(unit, vap_s + "_inlet_state")[0]
    vin.temperature.fix(T_VAP_IN)
    vin.pressure.fix(P_STAGE)
    for j, val in zip(MEA[:3], VAP_CONTROLS, strict=True):
        vin.flow[j].fix(scale_flow(val, j))

    for e in (1, 2):
        for p_idx, s in ((0, liq_s), (1, vap_s)):
            st = getattr(unit, s)[0, e]
            x_a = anchor.phase_mole_fractions(p_idx)
            for j in st.component_list:
                st.flow[j].set_value(scale_flow(anchor.amounts[p_idx] * x_a[MEA.index(j)], j))

    q1_spec = 1500.0
    adapter = adapt_mscontactor(
        unit,
        model=model,
        problem=stage_prob,
        temperature=R_Q0[0],
        counter_ion=OH,
        identity_component=AMINE,
        minimum_gap=0.01,
        continuation=CONTINUATION,
        derivatives=derivatives,
        streams=stream_order,
        engine_phases={liq_s: "L", vap_s: "V"},
        molar_masses=mw if is_mass else None,
        energy=True,
    )
    adapter.stages[0, 1].heat_duty.fix(q1_spec)
    _solve_energy(m)
    n_eq, rnk = _assert_square_full_rank(m)
    assert n_eq == rnk == (53 if swap_streams else 54)

    # Independent direct native enthalpies for every external boundary feed, side stream, and leaving column outlet.
    def direct_liq_h(temp_k: float, ctrls: tuple[float, float, float]) -> float:
        lp = replace(stage_prob, T=temp_k, P=P_STAGE, feed=_amounts(ctrls), phases=stage_prob.phases[:1])
        sol = eq.solve_equilibrium(model, lp)
        assert sol.success and sol.phase_count == 1
        return _direct_system_enthalpy(model, lp, sol)

    def direct_vap_h(temp_k: float, ctrls: tuple[float, float, float]) -> float:
        vp_phase = replace(stage_prob.phases[1], composition_guess=[c / sum(ctrls) for c in ctrls])  # type: ignore[index]
        vp = replace(stage_prob, T=temp_k, P=P_STAGE, feed=_amounts(ctrls), phases=[vp_phase], reactions=[], neutral_reference=None)
        sol = eq.solve_equilibrium(model, vp)
        assert sol.success and sol.phase_count == 1
        return _direct_system_enthalpy(model, vp, sol)

    h_lin = direct_liq_h(T_LIQ_IN, l_in_ctrl)
    h_side = direct_liq_h(t_side, l_side_ctrl)
    h_vin = direct_vap_h(T_VAP_IN, VAP_CONTROLS)

    # Check per-stage direct TP equilibrium replay and single-basis energy closure (duty counted once per stage).
    h_stage_liq_out: dict[int, float] = {}
    h_stage_vap_out: dict[int, float] = {}
    for e in (1, 2):
        t_e = float(p.value(getattr(unit, liq_s)[0, e].temperature))
        assert float(p.value(getattr(unit, vap_s)[0, e].temperature)) == pytest.approx(t_e, abs=1e-12)
        l_out_st = getattr(unit, liq_s)[0, e]
        v_out_st = getattr(unit, vap_s)[0, e]
        u_out = tuple(
            math.fsum(
                coeff
                * (
                    _mol_rate(l_out_st, sp, flow_basis, mw)
                    + (_mol_rate(v_out_st, sp, flow_basis, mw) if sp in v_out_st.component_list else 0.0)
                )
                for sp, coeff in INVENTORIES[k].items()
            )
            for k in ("CO2", "MEA", "H2O")
        )
        st_prob = replace(stage_prob, T=t_e, P=P_STAGE, feed=_amounts(u_out))  # type: ignore[arg-type]
        st_sol = eq.solve_equilibrium(model, st_prob)
        assert st_sol.success and st_sol.phase_count == 2
        h_sys_direct = _direct_system_enthalpy(model, st_prob, st_sol)
        assert float(p.value(adapter.stages[0, e].system_enthalpy)) == pytest.approx(h_sys_direct, rel=1e-8, abs=0.0)

        v_out_ctrls = tuple(_mol_rate(v_out_st, sp, flow_basis, mw) for sp in MEA[:3])
        u_liq_out = tuple(
            math.fsum(coeff * _mol_rate(l_out_st, sp, flow_basis, mw) for sp, coeff in INVENTORIES[k].items())
            for k in ("CO2", "MEA", "H2O")
        )
        h_stage_vap_out[e] = direct_vap_h(t_e, v_out_ctrls)  # type: ignore[arg-type]
        h_stage_liq_out[e] = direct_liq_h(t_e, u_liq_out)  # type: ignore[arg-type]
        assert h_stage_liq_out[e] + h_stage_vap_out[e] == pytest.approx(h_sys_direct, rel=1e-9, abs=0.0)

    # Stage 1, Stage 2, and overall column energy balances close to 1e-8 relative with Q1 counted once.
    h_out_1 = h_stage_liq_out[1] + h_stage_vap_out[1]
    h_out_2 = h_stage_liq_out[2] + h_stage_vap_out[2]
    assert abs((h_lin + h_side + h_stage_vap_out[2] + q1_spec) - h_out_1) <= 1e-8 * abs(h_out_1)
    assert abs((h_stage_liq_out[1] + h_vin + 0.0) - h_out_2) <= 1e-8 * abs(h_out_2)
    h_col_out = h_stage_liq_out[2] + h_stage_vap_out[1]
    assert abs((h_lin + h_side + h_vin + q1_spec) - h_col_out) <= 1e-8 * abs(h_col_out)


def _assert_no_live_zero_asl_controls(m: Any) -> None:
    """Every active ASL external function argument with a free Pyomo variable must be nonzero."""
    for con in m.component_data_objects(p.Constraint, active=True, descend_into=True):
        for call in identify_components(con.body, {ExternalFunctionExpression}):
            for arg in call.args:
                if isinstance(arg, str):
                    continue
                if any(True for _ in identify_variables(arg, include_fixed=False)):
                    assert float(p.value(arg)) != 0.0, f"Live zero ASL control in {con.name}: {arg}"


def _spectator_case() -> tuple[Mixture, eq.Problem, dict[str, float], dict[str, float]]:
    """Remove R4 and give the new spectator freedom zero-valued test calorics."""
    model, target = mea_reference()
    stage_prob = target(R_Q0)
    rxns_no_r4 = [rx for idx, rx in enumerate(stage_prob.reactions) if idx != 3]
    tc_base = _subset_thermochemistry(property_asl_record(model), MEA, MEA)
    assert tc_base is not None
    zero_iv = IdealInterval(
        250.0, 500.0, True, True, IdealCorrelation(IdealPolynomial([0.0], 298.15, 0.0, 0.0), tc_base.standard_pressure)
    )
    ivs = list(tc_base.component_intervals)
    ivs[MEA.index(CARBAMATE)] = [zero_iv]
    ivs[MEA.index(OH)] = [zero_iv]
    model_4rxn = Mixture(model.parameters, thermochemistry=ThermochemistryRecord(tc_base.standard_pressure, ivs))

    spec_liq = {CO2: 0.300, AMINE: 0.990, WATER: 7.800000000000001, AMINEH: 0.01, CARBAMATE: 0.01}
    spec_vap = dict(zip(MEA[:3], VAP_CONTROLS, strict=True))
    prob_4rxn = replace(
        stage_prob,
        reactions=rxns_no_r4,
        feed=eq.Amounts({k: spec_liq.get(k, 0.0) + spec_vap.get(k, 0.0) for k in MEA}),
    )
    return model_4rxn, prob_4rxn, spec_liq, spec_vap


def test_lean_unloaded_liquid_and_spectator_ion_reactive_vl_stages_match_direct_tp_ph() -> None:
    """Verify fixed unloaded CO2=0 liquid feed and 4-reaction conserved spectator carbamate balanced by AMINEH."""
    model, target = mea_reference()
    stage_prob = target(R_Q0)
    anchor = eq.solve_equilibrium(model, stage_prob)
    assert anchor.success and anchor.phase_count == 2

    def build_and_verify(
        case_model: Mixture,
        case_prob: eq.Problem,
        liq_feed: dict[str, float],
        vap_feed: dict[str, float],
        *,
        counter_ion: str,
        expected_h_liq: float,
    ) -> Any:
        liq_p = replace(case_prob, T=T_LIQ_IN, P=P_STAGE, feed=eq.Amounts(liq_feed), phases=case_prob.phases[:1])  # type: ignore[index]
        liq_sol = eq.solve_equilibrium(case_model, liq_p)
        assert liq_sol.success and liq_sol.phase_count == 1
        h_liq_direct = _direct_system_enthalpy(case_model, liq_p, liq_sol)
        assert h_liq_direct == pytest.approx(expected_h_liq, rel=1e-11, abs=1e-6)

        vap_tot = sum(vap_feed.values())
        vap_phase = replace(
            case_prob.phases[1],  # type: ignore[index]
            composition_guess=[vap_feed[k] / vap_tot for k in MEA[:3]],
        )
        vap_p = replace(
            case_prob, T=T_VAP_IN, P=P_STAGE, feed=eq.Amounts(vap_feed), phases=[vap_phase], reactions=[], neutral_reference=None
        )
        vap_sol = eq.solve_equilibrium(case_model, vap_p)
        assert vap_sol.success and vap_sol.phase_count == 1
        h_in = math.fsum([h_liq_direct, _direct_system_enthalpy(case_model, vap_p, vap_sol)])

        tp_direct = eq.solve_equilibrium(case_model, case_prob)
        assert tp_direct.success and tp_direct.phase_count == 2
        q_ind = _direct_system_enthalpy(case_model, case_prob, tp_direct) - h_in

        ph_prob = replace(case_prob, T=eq.Free(350.15), enthalpy_j=h_in)
        ph_direct = eq.solve_equilibrium(case_model, ph_prob)
        assert ph_direct.success and ph_direct.phase_count == 2 and ph_direct.temperature is not None
        ph_temp = float(ph_direct.temperature)

        def make_model() -> tuple[Any, Any]:
            m = p.ConcreteModel()
            m.fs = FlowsheetBlock(dynamic=False)
            m.fs.lp = FluidStreamParameters(phase="Liq", phase_kind="liquid", components=MEA)
            m.fs.vp = FluidStreamParameters(phase="Vap", phase_kind="vapor", components=MEA[:3])
            m.fs.unit = unit = MSContactor(
                number_of_finite_elements=1,
                streams={
                    "liquid": {"property_package": m.fs.lp, "has_energy_balance": False, "has_pressure_balance": True},
                    "vapor": {
                        "property_package": m.fs.vp,
                        "has_energy_balance": False,
                        "has_pressure_balance": False,
                        "flow_direction": FlowDirection.backward,
                    },
                },
            )
            for s, fd, t_in, p_idx in (("liquid", liq_feed, T_LIQ_IN, 0), ("vapor", vap_feed, T_VAP_IN, 1)):
                inlet = getattr(unit, s + "_inlet_state")[0]
                inlet.temperature.fix(t_in)
                inlet.pressure.fix(P_STAGE)
                x_init = tp_direct.phase_mole_fractions(p_idx)
                for j in getattr(unit, s).component_list:
                    inlet.flow[j].fix(fd.get(j, 0.0))
                    getattr(unit, s)[0, 1].flow[j].set_value(tp_direct.amounts[p_idx] * x_init[MEA.index(j)])
            ad = adapt_mscontactor(
                unit,
                model=case_model,
                problem=case_prob,
                temperature=R_Q0[0],
                counter_ion=counter_ion,
                identity_component=AMINE,
                minimum_gap=0.01,
                continuation=CONTINUATION,
                engine_phases={"liquid": "L", "vapor": "V"},
                energy=True,
            )
            return m, ad

        # Isothermal duty parity
        m_iso, ad_iso = make_model()
        assert float(p.value(ad_iso.stages[0, 1].liquid_inlet_enthalpy.enthalpy)) == pytest.approx(
            h_liq_direct, rel=1e-12, abs=0.0
        )
        _assert_no_live_zero_asl_controls(m_iso)
        m_iso.fs.unit.liquid[0, 1].temperature.fix(R_Q0[0])
        ad_iso.stages[0, 1].heat_duty.unfix()
        _solve_energy(m_iso)
        _assert_square_full_rank(m_iso)
        assert float(p.value(ad_iso.stages[0, 1].heat_duty)) == pytest.approx(q_ind, rel=1e-8, abs=0.0)

        # Adiabatic temperature and outlet species parity
        m_ad, ad_ad = make_model()
        _assert_no_live_zero_asl_controls(m_ad)
        _solve_energy(m_ad)
        _assert_square_full_rank(m_ad)
        t_got = float(p.value(m_ad.fs.unit.liquid[0, 1].temperature))
        assert abs(t_got - ph_temp) <= 1e-4
        total_in = sum(liq_feed.values()) + sum(vap_feed.values())
        for p_idx, s in ((0, "liquid"), (1, "vapor")):
            st_out = getattr(m_ad.fs.unit, s)[0, 1]
            x_exp = ph_direct.phase_mole_fractions(p_idx)
            for j in st_out.component_list:
                _assert_amount_parity(float(p.value(st_out.flow[j])), ph_direct.amounts[p_idx] * x_exp[MEA.index(j)], total_in)
        audit = ad_ad.audit()[0, 1]
        assert audit["cold"]["status"] == "same" and audit["charge"]["status"] == "passed"
        assert all(c["status"] == "same" for c in audit["conserved_outlets"].values())
        return m_ad.fs.unit

    # 1. Fixed unloaded lean MEA liquid inlet (CO2=0) absorbing CO2 from vapor (native H_liq = -2,257,140.873632 J).
    lean_liq = {CO2: 0.0, AMINE: LIQ_CONTROLS[1], WATER: LIQ_CONTROLS[2]}
    lean_vap = {CO2: R_Q0[2], AMINE: VAP_CONTROLS[1], WATER: VAP_CONTROLS[2]}
    build_and_verify(model, stage_prob, lean_liq, lean_vap, counter_ion=OH, expected_h_liq=-2257140.873632)

    # 2. 4-reaction MEA (R4 omitted) with conserved spectator carbamate balanced by protonated MEA
    # (native H_liq = -2,398,896.516658 J), verified for both OH- and AMINEH+ counter-ion elimination.
    model_4rxn, prob_4rxn, spec_liq, spec_vap = _spectator_case()
    for ci in (OH, AMINEH):
        u_solved = build_and_verify(
            model_4rxn, prob_4rxn, spec_liq, spec_vap, counter_ion=ci, expected_h_liq=-2398896.516658
        )
        assert float(p.value(u_solved.liquid[0, 1].flow[CARBAMATE])) == pytest.approx(0.01, rel=1e-10, abs=0.0)

    # Without a caloric reference for the spectator freedom, native reference_unavailable diagnostic is preserved.
    m_missing_ref = p.ConcreteModel()
    m_missing_ref.fs = FlowsheetBlock(dynamic=False)
    m_missing_ref.fs.lp = FluidStreamParameters(phase="Liq", phase_kind="liquid", components=MEA)
    m_missing_ref.fs.vp = FluidStreamParameters(phase="Vap", phase_kind="vapor", components=MEA[:3])
    m_missing_ref.fs.unit = u_missing = MSContactor(
        number_of_finite_elements=1,
        streams={
            "liquid": {"property_package": m_missing_ref.fs.lp, "has_energy_balance": False, "has_pressure_balance": True},
            "vapor": {
                "property_package": m_missing_ref.fs.vp,
                "has_energy_balance": False,
                "has_pressure_balance": False,
                "flow_direction": FlowDirection.backward,
            },
        },
    )
    for s, fd, t_in, p_idx in (("liquid", spec_liq, T_LIQ_IN, 0), ("vapor", spec_vap, T_VAP_IN, 1)):
        st_in = getattr(u_missing, s + "_inlet_state")[0]
        st_in.temperature.fix(t_in)
        st_in.pressure.fix(P_STAGE)
        x_a = anchor.phase_mole_fractions(p_idx)
        for j in getattr(u_missing, s).component_list:
            st_in.flow[j].fix(fd.get(j, 0.0))
            getattr(u_missing, s)[0, 1].flow[j].set_value(anchor.amounts[p_idx] * x_a[MEA.index(j)])
    with pytest.raises(RuntimeError, match=r"epcsaft_equilibrium:reference_unavailable:system\.enthalpy"):
        adapt_mscontactor(
            u_missing,
            model=model,
            problem=prob_4rxn,
            temperature=R_Q0[0],
            counter_ion=OH,
            identity_component=AMINE,
            minimum_gap=0.01,
            continuation=CONTINUATION,
            engine_phases={"liquid": "L", "vapor": "V"},
            energy=True,
        )


def test_reactive_vl_energy_refusals_and_nonreactive_ll_mass_preservation() -> None:
    """Verify missing-caloric, charge, G1, fixed-inlet, post-attach drift, mass, and reactive LL guards."""
    model, target = mea_reference()
    stage_prob = target(R_Q0)
    mw = dict(zip(MEA, model.parameters.molar_masses, strict=True))

    def fresh_unit(*, flow_basis: Any = MaterialFlowBasis.molar, liq_mw: dict[str, float] | None = None) -> tuple[Any, Any]:
        m = p.ConcreteModel()
        m.fs = FlowsheetBlock(dynamic=False)
        m.fs.lp = FluidStreamParameters(
            phase="Liq", phase_kind="liquid", flow_basis=flow_basis, components=MEA, mw_data=liq_mw
        )
        m.fs.vp = FluidStreamParameters(phase="Vap", phase_kind="vapor", flow_basis=flow_basis, components=MEA[:3])
        m.fs.unit = unit = MSContactor(
            number_of_finite_elements=1,
            streams={
                "liquid": {"property_package": m.fs.lp, "has_energy_balance": False, "has_pressure_balance": True},
                "vapor": {
                    "property_package": m.fs.vp,
                    "has_energy_balance": False,
                    "has_pressure_balance": False,
                    "flow_direction": FlowDirection.backward,
                },
            },
        )
        for s, ctrls, t_in in (("liquid", LIQ_CONTROLS, T_LIQ_IN), ("vapor", VAP_CONTROLS, T_VAP_IN)):
            inlet = getattr(unit, s + "_inlet_state")[0]
            inlet.temperature.fix(t_in)
            inlet.pressure.fix(P_STAGE)
            for j in getattr(unit, s).component_list:
                mol_v = dict(zip(MEA[:3], ctrls, strict=True)).get(j, 0.0)
                inlet.flow[j].fix(mol_v if flow_basis == MaterialFlowBasis.molar else mol_v * mw[j])
        return m, unit

    base_kwargs: dict[str, Any] = {
        "problem": stage_prob,
        "temperature": R_Q0[0],
        "counter_ion": OH,
        "identity_component": AMINE,
        "minimum_gap": 0.01,
        "continuation": CONTINUATION,
        "engine_phases": {"liquid": "L", "vapor": "V"},
        "energy": True,
    }

    # 1. Missing model thermochemistry or missing vapor-species caloric interval blocks the case.
    _, unit_bare = fresh_unit()
    with pytest.raises(RuntimeError, match="missing_thermochemistry"):
        adapt_mscontactor(unit_bare, model=Mixture(model.parameters), **base_kwargs)

    calorics = json.loads((DATA / "ideal-calorics.json").read_text())
    p0, comps = calorics["reference_pressure_pa"], calorics["components"]
    partial_intervals: list[list[IdealInterval]] = [[] for _ in MEA]
    for name in (CO2, WATER):
        lo, hi = comps[name]["range_k"]
        shomate = IdealShomate(tuple(comps[name]["coefficients"]), comps[name]["formation_enthalpy_j_per_mol"])
        partial_intervals[MEA.index(name)] = [IdealInterval(lo, hi, True, True, IdealCorrelation(shomate, p0))]
    partial_model = Mixture(model.parameters, thermochemistry=ThermochemistryRecord(p0, partial_intervals))
    _, unit_partial = fresh_unit()
    with pytest.raises(RuntimeError, match=r"(?i)missing_?thermochemistry|reference_unavailable"):
        adapt_mscontactor(unit_partial, model=partial_model, **base_kwargs)

    # 2. Inlet temperature outside reaction/caloric correlation range.
    _, unit_out_t = fresh_unit()
    unit_out_t.liquid_inlet_state[0].temperature.fix(1000.0)
    with pytest.raises((ValueError, RuntimeError), match="outside reaction correlation|outside_interval"):
        adapt_mscontactor(unit_out_t, model=model, **base_kwargs)

    # 3. Charge imbalance on stage or individual reactive liquid inlet/side stream is refused, never silently projected.
    _, unit_charge = fresh_unit()
    unit_charge.liquid_inlet_state[0].flow[AMINEH].fix(0.01)
    with pytest.raises(ValueError, match="Charge imbalance"):
        adapt_mscontactor(unit_charge, model=model, **base_kwargs)

    m_cancel = p.ConcreteModel()
    m_cancel.fs = FlowsheetBlock(dynamic=False)
    m_cancel.fs.lp = FluidStreamParameters(phase="Liq", phase_kind="liquid", components=MEA)
    m_cancel.fs.vp = FluidStreamParameters(phase="Vap", phase_kind="vapor", components=MEA[:3])
    m_cancel.fs.unit = u_cancel = MSContactor(
        number_of_finite_elements=1,
        streams={
            "liquid": {
                "property_package": m_cancel.fs.lp,
                "has_energy_balance": False,
                "has_pressure_balance": True,
                "side_streams": [1],
            },
            "vapor": {
                "property_package": m_cancel.fs.vp,
                "has_energy_balance": False,
                "has_pressure_balance": False,
                "flow_direction": FlowDirection.backward,
            },
        },
    )
    for st_l, scale_l, ion_sp in (
        (u_cancel.liquid_inlet_state[0], 0.85, AMINEH),
        (u_cancel.liquid_side_stream_state[0, 1], 0.15, OH),
    ):
        st_l.temperature.fix(T_LIQ_IN)
        st_l.pressure.fix(P_STAGE)
        for j in MEA:
            st_l.flow[j].fix(scale_l * dict(zip(MEA[:3], LIQ_CONTROLS, strict=True)).get(j, 0.0))
        st_l.flow[ion_sp].fix(0.005)
    u_cancel.vapor_inlet_state[0].temperature.fix(T_VAP_IN)
    u_cancel.vapor_inlet_state[0].pressure.fix(P_STAGE)
    for j, v_mol in zip(MEA[:3], VAP_CONTROLS, strict=True):
        u_cancel.vapor_inlet_state[0].flow[j].fix(v_mol)
    with pytest.raises(ValueError, match=r"liquid_inlet_state.*Charge imbalance"):
        adapt_mscontactor(u_cancel, model=model, **base_kwargs)

    # 4. Zero-total reactive liquid inlet is refused, and the live-zero guards follow the inlet and interstage records.
    _, unit_zero_tot = fresh_unit()
    for j in MEA:
        unit_zero_tot.liquid_inlet_state[0].flow[j].fix(0.0)
    with pytest.raises(ValueError, match="energy=True inlet requires positive total flow"):
        adapt_mscontactor(unit_zero_tot, model=model, **base_kwargs)

    _, unit_zero_free_liq = fresh_unit()
    unit_zero_free_liq.liquid_inlet_state[0].flow[CO2].unfix()
    unit_zero_free_liq.liquid_inlet_state[0].flow[CO2].set_value(0.0)
    reason = "inlet flow must be fixed" if caps.supports_zero_weight_properties() else r"carbon-dioxide is initialized at 0.*G1"
    with pytest.raises(ValueError, match=reason):
        adapt_mscontactor(unit_zero_free_liq, model=model, **base_kwargs)

    _, unit_zero_vap = fresh_unit()
    unit_zero_vap.vapor_inlet_state[0].flow[AMINE].unfix()
    unit_zero_vap.vapor_inlet_state[0].flow[AMINE].set_value(0.0)
    if caps.supports_zero_weight_properties():
        adapt_mscontactor(unit_zero_vap, model=model, **base_kwargs)
        assert not unit_zero_vap.vapor_inlet_state[0].flow[AMINE].fixed
    else:
        with pytest.raises(ValueError, match=r"monoethanolamine is initialized at 0.*G1"):
            adapt_mscontactor(unit_zero_vap, model=model, **base_kwargs)

    rxns_no_r4 = [rx for idx, rx in enumerate(stage_prob.reactions) if idx != 3]
    tc_base = _subset_thermochemistry(property_asl_record(model), MEA, MEA)
    assert tc_base is not None
    zero_iv = IdealInterval(
        250.0, 500.0, True, True, IdealCorrelation(IdealPolynomial([0.0], 298.15, 0.0, 0.0), tc_base.standard_pressure)
    )
    ivs_4 = list(tc_base.component_intervals)
    ivs_4[MEA.index(CARBAMATE)] = [zero_iv]
    ivs_4[MEA.index(OH)] = [zero_iv]
    model_4 = Mixture(model.parameters, thermochemistry=ThermochemistryRecord(tc_base.standard_pressure, ivs_4))
    prob_4_zero = replace(stage_prob, reactions=rxns_no_r4)
    anc = eq.solve_equilibrium(model, stage_prob)
    m_2s = p.ConcreteModel()
    m_2s.fs = FlowsheetBlock(dynamic=False)
    m_2s.fs.lp = FluidStreamParameters(phase="Liq", phase_kind="liquid", components=MEA)
    m_2s.fs.vp = FluidStreamParameters(phase="Vap", phase_kind="vapor", components=MEA[:3])
    m_2s.fs.unit = u_2s = MSContactor(
        number_of_finite_elements=2,
        streams={
            "liquid": {"property_package": m_2s.fs.lp, "has_energy_balance": False, "has_pressure_balance": True},
            "vapor": {
                "property_package": m_2s.fs.vp,
                "has_energy_balance": False,
                "has_pressure_balance": False,
                "flow_direction": FlowDirection.backward,
            },
        },
    )
    for s, ctrls, t_in in (("liquid", LIQ_CONTROLS, T_LIQ_IN), ("vapor", VAP_CONTROLS, T_VAP_IN)):
        st_b = getattr(u_2s, s + "_inlet_state")[0]
        st_b.temperature.fix(t_in)
        st_b.pressure.fix(P_STAGE)
        for j in getattr(u_2s, s).component_list:
            st_b.flow[j].fix(dict(zip(MEA[:3], ctrls, strict=True)).get(j, 0.0))
    for e_idx in (1, 2):
        for p_idx, s in ((0, "liquid"), (1, "vapor")):
            x_a = anc.phase_mole_fractions(p_idx)
            for j in getattr(u_2s, s).component_list:
                getattr(u_2s, s)[0, e_idx].flow[j].set_value(anc.amounts[p_idx] * x_a[MEA.index(j)])
    if caps.supports_zero_weight_properties():
        adapt_mscontactor(u_2s, model=model_4, **(base_kwargs | {"problem": prob_4_zero}))
        assert p.value(u_2s.liquid[0, 1].flow[CARBAMATE]) == 0
    else:
        with pytest.raises(ValueError, match=r"carbamate-anion is initialized at 0.*G1"):
            adapt_mscontactor(u_2s, model=model_4, **(base_kwargs | {"problem": prob_4_zero}))

    # 5. Pre-fixed stage outlet temperature and unfixed reactive liquid inlet temperature or flow are refused.
    _, unit_fixed_out = fresh_unit()
    unit_fixed_out.liquid[0, 1].temperature.fix(R_Q0[0])
    with pytest.raises(ValueError, match="must be unfixed before adapt_mscontactor"):
        adapt_mscontactor(unit_fixed_out, model=model, **base_kwargs)

    _, unit_live_lin = fresh_unit()
    unit_live_lin.liquid_inlet_state[0].temperature.unfix()
    with pytest.raises(ValueError, match="single-phase reactive inlet temperature must be fixed"):
        adapt_mscontactor(unit_live_lin, model=model, **base_kwargs)

    _, unit_live_flow = fresh_unit()
    unit_live_flow.liquid_inlet_state[0].flow[AMINE].unfix()
    with pytest.raises(ValueError, match="single-phase reactive inlet flow must be fixed"):
        adapt_mscontactor(unit_live_flow, model=model, **base_kwargs)

    # 6. Post-attachment mutation or unfixing of single-phase reactive inlet T, P, or any weight/flow is caught.
    m_drift, unit_drift = fresh_unit()
    adapt_mscontactor(unit_drift, model=model, **base_kwargs)
    unit_drift.liquid_inlet_state[0].temperature.fix(T_LIQ_IN + 1.0)
    with pytest.raises(ValueError, match="differs from attached"):
        _solve_energy(m_drift)
    unit_drift.liquid_inlet_state[0].temperature.fix(T_LIQ_IN)
    unit_drift.liquid_inlet_state[0].flow[CO2].fix(LIQ_CONTROLS[0] + 0.01)
    with pytest.raises(ValueError, match="differs from attached"):
        check_reactive_inlets(m_drift)
    unit_drift.liquid_inlet_state[0].flow[CO2].fix(LIQ_CONTROLS[0])
    # Conserved-inventory-preserving mutation of individual weights (missed by reduced-control guards) is also caught.
    unit_drift.liquid_inlet_state[0].flow[CO2].fix(LIQ_CONTROLS[0] - 0.01)
    unit_drift.liquid_inlet_state[0].flow[AMINE].fix(LIQ_CONTROLS[1] - 0.02)
    unit_drift.liquid_inlet_state[0].flow[AMINEH].fix(0.01)
    unit_drift.liquid_inlet_state[0].flow[CARBAMATE].fix(0.01)
    with pytest.raises(ValueError, match="differs from attached"):
        check_reactive_inlets(m_drift)
    unit_drift.liquid_inlet_state[0].flow[CO2].fix(LIQ_CONTROLS[0])
    unit_drift.liquid_inlet_state[0].flow[AMINE].fix(LIQ_CONTROLS[1])
    unit_drift.liquid_inlet_state[0].flow[AMINEH].fix(0.0)
    unit_drift.liquid_inlet_state[0].flow[CARBAMATE].fix(0.0)
    for j in MEA:
        unit_drift.liquid_inlet_state[0].flow[j].fix(0.0)
    with pytest.raises(ValueError, match="energy=True inlet requires positive total flow"):
        check_reactive_inlets(m_drift)
    for j in MEA:
        unit_drift.liquid_inlet_state[0].flow[j].fix(dict(zip(MEA[:3], LIQ_CONTROLS, strict=True)).get(j, 0.0))
    unit_drift.liquid_inlet_state[0].flow[AMINE].unfix()
    with pytest.raises(ValueError, match="unfixed after attachment"):
        check_reactive_inlets(m_drift)
    unit_drift.liquid_inlet_state[0].flow[AMINE].fix(LIQ_CONTROLS[1])
    unit_drift.liquid_inlet_state[0].temperature.unfix()
    with pytest.raises(ValueError, match="unfixed after attachment"):
        _solve_energy(m_drift)

    # 7. Rounded packet masses, conflicting or stoichiometrically inconsistent stream molar masses in mass basis,
    # and reaction species outside liquid support.
    _, unit_rounded_mw = fresh_unit(flow_basis=MaterialFlowBasis.mass)
    with pytest.raises(ValueError, match="does not conserve mass"):
        adapt_mscontactor(unit_rounded_mw, model=model, **base_kwargs)
    assert not hasattr(unit_rounded_mw, "equilibrium_stages")

    _, unit_inconsistent_mw = fresh_unit(flow_basis=MaterialFlowBasis.mass, liq_mw={**mw, WATER: 0.018})
    with pytest.raises(ValueError, match="conflicting molar masses|does not conserve mass"):
        adapt_mscontactor(unit_inconsistent_mw, model=model, **base_kwargs)

    consistent_018 = consistent_mea_masses(0.018)
    _, unit_conflict_mw = fresh_unit(flow_basis=MaterialFlowBasis.mass, liq_mw=consistent_018)
    with pytest.raises(ValueError, match="conflicting molar masses|conflicts with stream mw_comp"):
        adapt_mscontactor(unit_conflict_mw, model=model, molar_masses={WATER: 0.01801528}, **base_kwargs)

    bad_rxn_prob = replace(
        stage_prob,
        phases=[
            replace(stage_prob.phases[0], support=MEA[1:]),  # type: ignore[index]
            stage_prob.phases[1],  # type: ignore[index]
        ],
    )
    _, unit_bad_sup = fresh_unit()
    with pytest.raises(ValueError, match="must belong to declared liquid support"):
        adapt_mscontactor(unit_bad_sup, model=model, **(base_kwargs | {"problem": bad_rxn_prob}))

    # 8. An unconfigured reactive LL feed is refused. Nonreactive LL energy works in mass basis.
    rxn_ll = reacting()
    m_rll = p.ConcreteModel()
    m_rll.fs = FlowsheetBlock(dynamic=False)
    m_rll.fs.ap = FluidStreamParameters(phase="Aq", flow_basis=MaterialFlowBasis.mass, components=tuple(rxn_ll.feed))
    m_rll.fs.op = FluidStreamParameters(phase="Org", flow_basis=MaterialFlowBasis.mass, components=tuple(rxn_ll.feed))
    m_rll.fs.unit = MSContactor(
        number_of_finite_elements=1,
        streams={
            "aqueous": {"property_package": m_rll.fs.ap, "has_energy_balance": False, "has_pressure_balance": True},
            "organic": {
                "property_package": m_rll.fs.op,
                "has_energy_balance": False,
                "has_pressure_balance": False,
                "flow_direction": FlowDirection.backward,
            },
        },
    )
    reason = "inlet flow must be fixed" if caps.supports_phase_enthalpy() else r"nonreactive stages only.*S4c-2"
    with pytest.raises(ValueError, match=reason):
        adapt_mscontactor(
            m_rll.fs.unit,
            model=rxn_ll.model,
            problem=rxn_ll.problem,
            temperature=298.15,
            energy=True,
            **rxn_ll.options,
        )

    lle = liquids()
    lle_comps = tuple(lle.model.component_ids)
    lle_mw = dict(zip(lle_comps, lle.model.parameters.molar_masses, strict=True))
    m_lle = p.ConcreteModel()
    m_lle.fs = FlowsheetBlock(dynamic=False)
    m_lle.fs.ap = FluidStreamParameters(phase="Aq", flow_basis=MaterialFlowBasis.mass, components=lle_comps)
    m_lle.fs.op = FluidStreamParameters(phase="Org", flow_basis=MaterialFlowBasis.mass, components=lle_comps)
    m_lle.fs.unit = u_lle = MSContactor(
        number_of_finite_elements=1,
        streams={
            "aqueous": {"property_package": m_lle.fs.ap, "has_energy_balance": False, "has_pressure_balance": True},
            "organic": {
                "property_package": m_lle.fs.op,
                "has_energy_balance": False,
                "has_pressure_balance": False,
                "flow_direction": FlowDirection.backward,
            },
        },
    )
    for s, vals, t_s in (("aqueous", (1.0, 0.01), 298.15), ("organic", (0.01, 0.29), 318.15)):
        st_in = getattr(u_lle, s + "_inlet_state")[0]
        st_in.temperature.fix(t_s)
        st_in.pressure.fix(1e5)
        for comp_name, n_mol in zip(lle_comps, vals, strict=True):
            st_in.flow[comp_name].fix(n_mol * lle_mw[comp_name])
            getattr(u_lle, s)[0, 1].flow[comp_name].set_value(0.3 * lle_mw[comp_name])
    ad_lle = adapt_mscontactor(
        u_lle, model=lle.model, problem=lle.problem, temperature=298.15, energy=True, **lle.options
    )
    _solve_energy(m_lle)
    _assert_square_full_rank(m_lle)
    assert 298.15 < float(p.value(u_lle.aqueous[0, 1].temperature)) < 318.15
    assert float(p.value(ad_lle.stages[0, 1].heat_duty)) == 0.0
