"""P7 steady-state LL/VL and molar/mass MSContactor stream mapping, side feeds, and row selection."""

from dataclasses import replace
from math import fsum
from typing import TYPE_CHECKING, Any

import epcsaft as engine
import numpy as np
import pyomo.environ as p  # type: ignore[import-untyped]
import pytest
from engine_inputs import NACL, packet_root
from epcsaft import equilibrium as eq
from equilibrium_cases import D1, T, reacting
from idaes.core import (  # type: ignore[import-untyped]
    Component,
    FlowDirection,
    FlowsheetBlock,
    LiquidPhase,
    MaterialFlowBasis,
    PhysicalParameterBlock,
    StateBlock,
    StateBlockData,
    VaporPhase,
    declare_process_block_class,
)
from idaes.core.util import DiagnosticsToolbox  # type: ignore[import-untyped]
from idaes.core.util import scaling as iscale  # type: ignore[import-untyped]
from idaes.core.util.model_statistics import degrees_of_freedom  # type: ignore[import-untyped]
from idaes.models.unit_models import MSContactor  # type: ignore[import-untyped]
from pyomo.common.config import ConfigValue  # type: ignore[import-untyped]
from pyomo.util.check_units import assert_units_consistent, check_units_equivalent  # type: ignore[import-untyped]
from test_conserved_energy import AMINE, MEA, OH, R_Q0, mea_reference
from test_conserved_energy import INVENTORIES as MEA_INVENTORIES

from epcsaft_pse import _capabilities as caps
from epcsaft_pse import (
    adapt_mscontactor,
    get_coupled_cyipopt_solver,
    mscontactor_reactions,
)
from epcsaft_pse.examples.reactive_sx import AQ, AQUEOUS_INLET_SHARE, ORG
from epcsaft_pse.examples.tests.test_reactive_sx import INVENTORIES as SX_INVENTORIES

u = p.units
C1C2 = ("methane", "ethane")
ION_MASSES = {"sodium-cation": 0.02298977, "chloride-anion": 0.035453}

if TYPE_CHECKING:

    class FluidStreamParameters(PhysicalParameterBlock): ...

    class FluidStreamState(StateBlock): ...


@declare_process_block_class("FluidStreamParameters")
class FluidStreamParameterData(PhysicalParameterBlock):
    """Single-phase liquid or vapor stream package on molar or mass material-flow terms."""

    CONFIG = PhysicalParameterBlock.CONFIG()
    CONFIG.declare("phase", ConfigValue())
    CONFIG.declare("phase_kind", ConfigValue(default="liquid"))
    CONFIG.declare("flow_basis", ConfigValue(default=MaterialFlowBasis.molar))
    CONFIG.declare("components", ConfigValue())
    CONFIG.declare("mw_data", ConfigValue(default=None))

    def build(self) -> None:
        super().build()
        phase_cls = LiquidPhase if self.config.phase_kind == "liquid" else VaporPhase
        self.add_component(self.config.phase, phase_cls())
        for j in self.config.components:
            self.add_component(j, Component())
        if self.config.mw_data is not None:
            self.mw_comp = p.Param(
                list(self.config.mw_data),
                initialize=dict(self.config.mw_data),
                units=u.kg / u.mol,
                mutable=False,
            )
        self._state_block_class = FluidStreamState

    @classmethod
    def define_metadata(cls, obj: Any) -> None:
        obj.add_default_units({"time": u.s, "length": u.m, "mass": u.kg, "amount": u.mol, "temperature": u.K})


@declare_process_block_class("FluidStreamState", block_class=StateBlock)
class FluidStreamStateData(StateBlockData):
    def build(self) -> None:
        super().build()
        flow_unit = u.mol / u.s if self.params.config.flow_basis == MaterialFlowBasis.molar else u.kg / u.s
        self.flow = p.Var(self.component_list, units=flow_unit, initialize=0.0)
        self.temperature = p.Var(units=u.K, initialize=298.15)
        self.pressure = p.Var(units=u.Pa, initialize=1e5)

    def define_state_vars(self) -> dict[str, Any]:
        return {"flow": self.flow, "temperature": self.temperature, "pressure": self.pressure}

    def get_material_flow_basis(self) -> Any:
        return self.params.config.flow_basis

    def get_material_flow_terms(self, phase: str, j: str) -> Any:
        return self.flow[j]


def _assert_amount_parity(actual: float, expected: float, total_inlet_mol_s: float) -> None:
    tol = 1e-8 * abs(expected) + 1e-10 * total_inlet_mol_s
    assert abs(actual - expected) <= tol, (actual, expected, abs(actual - expected), tol)


def _assert_square_full_rank(m: Any) -> tuple[int, int]:
    assert_units_consistent(m)
    assert degrees_of_freedom(m) == 0
    DiagnosticsToolbox(m).assert_no_structural_warnings()
    jac, _ = iscale.get_jacobian(m)
    dense = jac.toarray()
    n_eq, n_var = dense.shape
    assert n_eq == n_var
    computed_rank = int(np.linalg.matrix_rank(dense))
    assert computed_rank == n_eq, (n_eq, computed_rank)
    return n_eq, computed_rank


def _solve_coupled(m: Any) -> None:
    res = get_coupled_cyipopt_solver(m, tol=1e-12, constr_viol_tol=1e-12).solve(m)
    assert res.solver.termination_condition == p.TerminationCondition.optimal, res.solver


def _mol_flow(st: Any, key: str, basis: Any, mw: dict[str, float]) -> float:
    raw = float(p.value(st.flow[key]))
    return raw if basis == MaterialFlowBasis.molar else raw / mw[key]


def _mass_flow(st: Any, key: str, basis: Any, mw: dict[str, float]) -> float:
    raw = float(p.value(st.flow[key]))
    return raw * mw[key] if basis == MaterialFlowBasis.molar else raw


def consistent_mea_masses(water_mw: float = 0.01801528) -> dict[str, float]:
    """Mass-consistent MEA species molar masses (kg/mol) conserving mass across R1-R5."""
    mh, mc, mn, mo = 0.00100794, 0.0120107, 0.0140067, 0.0159994
    m_co2 = mc + 2.0 * mo
    m_mea = 2.0 * mc + 7.0 * mh + mn + mo
    return {
        "carbon-dioxide": m_co2,
        "monoethanolamine": m_mea,
        "water": water_mw,
        "protonated-monoethanolamine": m_mea + mh,
        "carbamate-anion": m_mea + m_co2 - mh,
        "bicarbonate-anion": water_mw + m_co2 - mh,
        "carbonate-anion": water_mw + m_co2 - 2.0 * mh,
        "hydronium-cation": water_mw + mh,
        "hydroxide-anion": water_mw - mh,
    }


def _build_vle_contactor(
    flow_basis: Any,
    *,
    swap_labels: bool = False,
) -> tuple[engine.Mixture, eq.Problem, Any, Any, dict[str, float]]:
    """Three-stage countercurrent methane/ethane VLE contactor at 200 K, 2.0 MPa with stage-2 side feed."""
    model = engine.Mixture(engine.Parameters.from_packets(packet_root(), [("gross-2001-methane-ethane/3", C1C2)]))
    mw_native = dict(zip(C1C2, model.parameters.molar_masses, strict=True))
    aliases = {"C2": "ethane", "C1": "methane"} if swap_labels else {"methane": "methane", "ethane": "ethane"}
    inv_alias = {native: fs_key for fs_key, native in aliases.items()}
    mw_fs = {fs_key: mw_native[native] for fs_key, native in aliases.items()}
    comps = tuple(aliases.keys())

    liq_phase = eq.Phase("L_eng", kind="liquid", support=C1C2, composition_guess=(0.30, 0.70))
    vap_phase = eq.Phase("V_eng", kind="vapor", support=C1C2, composition_guess=(0.88, 0.12))
    phases = [vap_phase, liq_phase] if swap_labels else [liq_phase, vap_phase]
    identity = inv_alias["methane" if swap_labels else "ethane"]

    problem = eq.Problem(
        T=200.0,
        P=2.0e6,
        feed=eq.Amounts({"methane": 0.5, "ethane": 0.5}),
        phases=phases,
    )

    liq_stream = "solvent" if swap_labels else "liquid"
    vap_stream = "gas" if swap_labels else "vapor"
    stream_order = (vap_stream, liq_stream) if swap_labels else (liq_stream, vap_stream)

    m = p.ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.liq_params = FluidStreamParameters(
        phase="Liq",
        phase_kind="liquid",
        flow_basis=flow_basis,
        components=comps,
    )
    m.fs.vap_params = FluidStreamParameters(
        phase="Vap",
        phase_kind="vapor",
        flow_basis=flow_basis,
        components=comps,
    )
    stream_cfg: dict[str, dict[str, Any]] = {}
    for s in stream_order:
        is_liq = s == liq_stream
        stream_cfg[s] = {
            "property_package": m.fs.liq_params if is_liq else m.fs.vap_params,
            "has_energy_balance": False,
            "has_pressure_balance": (not is_liq) if swap_labels else is_liq,
            "has_pressure_change": ((not is_liq) if swap_labels else is_liq),
            "flow_direction": FlowDirection.forward if is_liq else FlowDirection.backward,
            "side_streams": [2] if is_liq else None,
        }
    m.fs.unit = unit = MSContactor(number_of_finite_elements=3, streams=stream_cfg)

    liq_mol = {"methane": 0.15, "ethane": 0.85}
    vap_mol = {"methane": 0.85, "ethane": 0.15}
    side_mol = {"methane": 0.05, "ethane": 0.15}
    seed_liq = {"methane": 0.35, "ethane": 0.65}
    seed_vap = {"methane": 0.85, "ethane": 0.15}

    def to_basis(moles: float, fs_key: str) -> float:
        return moles if flow_basis == MaterialFlowBasis.molar else moles * mw_fs[fs_key]

    for s, feed_map, seed_map, p_in in (
        (liq_stream, liq_mol, seed_liq, 2.0e6),
        (vap_stream, vap_mol, seed_vap, 2.02e6),
    ):
        inlet = getattr(unit, s + "_inlet_state")[0]
        inlet.temperature.fix(200.0)
        inlet.pressure.fix(p_in)
        for native, mol_rate in feed_map.items():
            k = inv_alias[native]
            inlet.flow[k].fix(to_basis(mol_rate, k))
            for st in getattr(unit, s).values():
                st.flow[k].set_value(to_basis(seed_map[native], k))

    side = getattr(unit, liq_stream + "_side_stream_state")[0, 2]
    side.temperature.fix(200.0)
    if unit.config.streams[liq_stream].has_pressure_balance:
        side.pressure.set_value(1.99e6)
    else:
        side.pressure.fix(2.01e6)
    for native, mol_rate in side_mol.items():
        k = inv_alias[native]
        side.flow[k].fix(to_basis(mol_rate, k))

    p_owner = vap_stream if swap_labels else liq_stream
    getattr(unit, p_owner + "_deltaP").fix(-1.0e4)

    adapter = adapt_mscontactor(
        unit,
        model=model,
        problem=problem,
        temperature=200.0,
        identity_component=identity,
        minimum_gap=0.05,
        streams=stream_order if swap_labels else None,
        species=aliases,
        engine_phases={liq_stream: "L_eng", vap_stream: "V_eng"},
    )
    return model, problem, m, adapter, mw_fs


def test_nonreactive_vl_molar_mass_side_feed_and_swapped_labels() -> None:
    runs: dict[tuple[str, bool], dict[tuple[int, str, str], float]] = {}
    for basis_name, basis in (("molar", MaterialFlowBasis.molar), ("mass", MaterialFlowBasis.mass)):
        for swapped in (False, True):
            model, problem, m, adapter, mw_fs = _build_vle_contactor(basis, swap_labels=swapped)
            unit = m.fs.unit
            _solve_coupled(m)
            _assert_square_full_rank(m)
            for stage_audit in adapter.audit().values():
                assert stage_audit["cold"]["status"] == "same"
                assert stage_audit["stability"]["status"] == "none found (not a certificate)"
                assert all(c["status"] == "same" for c in stage_audit["conserved_outlets"].values())

            liq_s = "solvent" if swapped else "liquid"
            vap_s = "gas" if swapped else "vapor"
            aliases = {"C2": "ethane", "C1": "methane"} if swapped else {"methane": "methane", "ethane": "ethane"}
            inv_alias = {native: k for k, native in aliases.items()}

            liq_in = getattr(unit, liq_s + "_inlet_state")[0]
            vap_in = getattr(unit, vap_s + "_inlet_state")[0]
            side_in = getattr(unit, liq_s + "_side_stream_state")[0, 2]
            liq_out = getattr(unit, liq_s)[0, 3]
            vap_out = getattr(unit, vap_s)[0, 1]

            total_in_mol = sum(
                _mol_flow(liq_in, inv_alias[c], basis, mw_fs)
                + _mol_flow(vap_in, inv_alias[c], basis, mw_fs)
                + _mol_flow(side_in, inv_alias[c], basis, mw_fs)
                for c in C1C2
            )
            for c in C1C2:
                k = inv_alias[c]
                n_in = (
                    _mol_flow(liq_in, k, basis, mw_fs)
                    + _mol_flow(vap_in, k, basis, mw_fs)
                    + _mol_flow(side_in, k, basis, mw_fs)
                )
                n_out = _mol_flow(liq_out, k, basis, mw_fs) + _mol_flow(vap_out, k, basis, mw_fs)
                assert abs(n_out - n_in) <= 1e-10 * n_in
                m_in = (
                    _mass_flow(liq_in, k, basis, mw_fs)
                    + _mass_flow(vap_in, k, basis, mw_fs)
                    + _mass_flow(side_in, k, basis, mw_fs)
                )
                m_out = _mass_flow(liq_out, k, basis, mw_fs) + _mass_flow(vap_out, k, basis, mw_fs)
                assert abs(m_out - m_in) <= 1e-10 * m_in

            projected: dict[tuple[int, str, str], float] = {}
            for e in (1, 2, 3):
                l_in = liq_in if e == 1 else getattr(unit, liq_s)[0, e - 1]
                v_in = vap_in if e == 3 else getattr(unit, vap_s)[0, e + 1]
                stage_feed = {
                    c: _mol_flow(l_in, inv_alias[c], basis, mw_fs)
                    + _mol_flow(v_in, inv_alias[c], basis, mw_fs)
                    + (_mol_flow(side_in, inv_alias[c], basis, mw_fs) if e == 2 else 0.0)
                    for c in C1C2
                }
                stage_p = float(p.value(getattr(unit, liq_s)[0, e].pressure))
                direct = eq.solve_equilibrium(model, replace(problem, P=stage_p, feed=eq.Amounts(stage_feed)))
                assert direct.success and direct.phase_count == 2, direct.message
                liq_idx = 1 if swapped else 0
                vap_idx = 0 if swapped else 1
                for phase_label, st_name, p_idx in (("L", liq_s, liq_idx), ("V", vap_s, vap_idx)):
                    st_out = getattr(unit, st_name)[0, e]
                    x = direct.phase_mole_fractions(p_idx)
                    for c_idx, c in enumerate(C1C2):
                        expected = direct.amounts[p_idx] * x[c_idx]
                        got = _mol_flow(st_out, inv_alias[c], basis, mw_fs)
                        _assert_amount_parity(got, expected, total_in_mol)
                        projected[e, phase_label, c] = got
            # Negative control on one run: imposing both L and V rows of methane (replacing V ethane) duplicates methane conservation and drops rank by 1.
            if basis == MaterialFlowBasis.mass and not swapped:
                blk = adapter.stages[0, 1].equilibrium
                imp_key = ("phase_comp_amount", ("V_eng", "ethane"))
                row = blk.output_constraints[imp_key]
                saved_expr = row.expr
                saved_sf = iscale.get_scaling_factor(row)
                conserved_var = unit.liquid[0, 1].flow["methane"]
                dup_expr = blk._equilibrium.row(("phase_comp_amount", ("L_eng", "methane"))) * (
                    mw_fs["methane"] * u.kg / u.s
                )
                row.set_value(conserved_var == dup_expr)
                iscale.set_scaling_factor(row, 1.0 / abs(float(p.value(conserved_var))))
                dup_jac, _ = iscale.get_jacobian(m)
                assert int(np.linalg.matrix_rank(dup_jac.toarray())) == dup_jac.shape[0] - 1
                row.set_value(saved_expr)
                iscale.set_scaling_factor(row, saved_sf)

            runs[basis_name, swapped] = projected

    # Same stage pressures for equal swap_labels setting: molar and mass projections agree to parity.
    for swapped in (False, True):
        ref = runs["molar", swapped]
        got_mass = runs["mass", swapped]
        for key, n_ref in ref.items():
            _assert_amount_parity(got_mass[key], n_ref, 2.2)


@pytest.mark.parametrize("water_mw", [0.01801528, 0.018])
def test_electrolyte_vl_structural_zeros_and_stream_water_mass(water_mw: float) -> None:
    """Ion-free vapor structural zeros and preservation of each stream's actual declared water molar mass."""
    model = engine.Mixture(engine.Parameters.from_packets(packet_root(), [("held-2014-strategy2/1", NACL)]))
    aliases = {"H2O": "water", "Na_+": "sodium-cation", "Cl_-": "chloride-anion"}
    problem = eq.Problem(
        T=298.15,
        P=2800.0,
        feed=eq.Amounts({"water": 10.0, "sodium-cation": 0.3, "chloride-anion": 0.3}),
        phases=[
            eq.Phase("brine", kind="liquid", support=NACL, composition_guess=(0.90, 0.05, 0.05)),
            eq.Phase("steam", kind="vapor", support=("water",), composition_guess=(1.0,)),
        ],
    )
    use_stream_mw = water_mw != 0.01801528
    full_mw = {"H2O": water_mw, "Na_+": ION_MASSES["sodium-cation"], "Cl_-": ION_MASSES["chloride-anion"]}
    mw_data_liq = full_mw if use_stream_mw else None
    mw_data_vap = {"H2O": water_mw} if use_stream_mw else None
    supplied_mw = None if use_stream_mw else {"Na_+": ION_MASSES["sodium-cation"], "Cl_-": ION_MASSES["chloride-anion"]}

    molar_flows_in = {"brine": {"H2O": 8.0, "Na_+": 0.3, "Cl_-": 0.3}, "steam": {"H2O": 2.0}}
    total_in_mol = 10.6
    results: dict[str, dict[tuple[str, str], float]] = {}

    for basis_name, basis in (("molar", MaterialFlowBasis.molar), ("mass", MaterialFlowBasis.mass)):
        m = p.ConcreteModel()
        m.fs = FlowsheetBlock(dynamic=False)
        m.fs.liq_params = FluidStreamParameters(
            phase="Liq",
            phase_kind="liquid",
            flow_basis=basis,
            components=("H2O", "Na_+", "Cl_-"),
            mw_data=mw_data_liq,
        )
        m.fs.vap_params = FluidStreamParameters(
            phase="Vap",
            phase_kind="vapor",
            flow_basis=basis,
            components=("H2O",),
            mw_data=mw_data_vap,
        )
        m.fs.unit = unit = MSContactor(
            number_of_finite_elements=1,
            streams={
                "brine": {
                    "property_package": m.fs.liq_params,
                    "has_energy_balance": False,
                    "has_pressure_balance": True,
                    "flow_direction": FlowDirection.forward,
                },
                "steam": {
                    "property_package": m.fs.vap_params,
                    "has_energy_balance": False,
                    "has_pressure_balance": False,
                    "flow_direction": FlowDirection.backward,
                },
            },
        )
        for s, comp_flows in molar_flows_in.items():
            inlet = getattr(unit, s + "_inlet_state")[0]
            inlet.temperature.fix(298.15)
            inlet.pressure.fix(2800.0)
            out = getattr(unit, s)[0, 1]
            for k, n_val in comp_flows.items():
                val = n_val if basis == MaterialFlowBasis.molar else n_val * full_mw[k]
                inlet.flow[k].fix(val)
                out.flow[k].set_value(val)

        adapter = adapt_mscontactor(
            unit,
            model=model,
            problem=problem,
            temperature=298.15,
            identity_component="Na_+",
            minimum_gap=0.01,
            counter_ion="Cl_-",
            species=aliases,
            molar_masses=supplied_mw,
        )
        # Ions are structurally absent from the vapor stream and transfer set.
        assert set(unit.steam.component_list) == {"H2O"}
        assert adapter.imposed == (("steam", "H2O"),)
        _solve_coupled(m)
        _assert_square_full_rank(m)

        audit = adapter.audit()[0, 1]
        assert audit["cold"]["status"] == "same" and audit["charge"]["status"] == "passed"
        assert audit["stability"]["status"] == "none found (not a certificate)"
        assert set(audit["conserved_outlets"]) == {("brine", "H2O"), ("brine", "Na_+"), ("brine", "Cl_-")}
        assert all(v["status"] == "same" for v in audit["conserved_outlets"].values())

        # Verify exact zero vapor ion rows on the Engine equilibrium callback.
        eq_rows = adapter.stages[0, 1].equilibrium._equilibrium
        assert eq_rows is not None
        for ion in ("Na_+", "Cl_-"):
            assert float(p.value(eq_rows.row(("phase_comp_amount", ("steam", ion))))) == 0.0

        projected: dict[tuple[str, str], float] = {}
        for s in ("brine", "steam"):
            st = getattr(unit, s)[0, 1]
            for k in st.component_list:
                raw = float(p.value(st.flow[k]))
                projected[s, k] = raw if basis == MaterialFlowBasis.molar else raw / full_mw[k]

        # Charge and mass closure on solved outlets.
        assert abs(projected["brine", "Na_+"] - projected["brine", "Cl_-"]) <= 1e-10 * projected["brine", "Na_+"]
        if basis == MaterialFlowBasis.mass:
            m_in = sum(
                float(p.value(getattr(unit, s + "_inlet_state")[0].flow[k]))
                for s, cf in molar_flows_in.items()
                for k in cf
            )
            m_out = sum(
                float(p.value(getattr(unit, s)[0, 1].flow[k]))
                for s in ("brine", "steam")
                for k in getattr(unit, s).component_list
            )
            assert abs(m_out - m_in) <= 1e-10 * m_in
        results[basis_name] = projected

    direct = eq.solve_equilibrium(model, problem)
    assert direct.success and direct.phase_count == 2
    expected = {
        ("brine", "H2O"): direct.amounts[0] * direct.phase_mole_fractions(0)[0],
        ("brine", "Na_+"): direct.amounts[0] * direct.phase_mole_fractions(0)[1],
        ("brine", "Cl_-"): direct.amounts[0] * direct.phase_mole_fractions(0)[2],
        ("steam", "H2O"): direct.amounts[1] * direct.phase_mole_fractions(1)[0],
    }
    for key, n_exp in expected.items():
        _assert_amount_parity(results["molar"][key], n_exp, total_in_mol)
        _assert_amount_parity(results["mass"][key], results["molar"][key], total_in_mol)


@pytest.mark.parametrize("predeclare", [False, True])
@pytest.mark.parametrize("swap_labels", [False, True])
def test_reactive_ll_mass_and_molar_closure_side_feed_and_label_invariance(
    predeclare: bool, swap_labels: bool
) -> None:
    """Two-stage reactive LL cascade with side feed, omitted reaction_keys, mass-consistent extents, and swap invariance."""
    case = reacting()
    mw = dict(zip(D1, case.model.parameters.molar_masses, strict=True))
    comps = tuple(reversed(D1)) if swap_labels else D1
    aq_s, org_s = ("raf", "ext") if swap_labels else (AQ, ORG)
    stream_order = (org_s, aq_s) if swap_labels else (aq_s, org_s)
    phases_list = list(reversed(case.problem.phases)) if swap_labels else list(case.problem.phases)  # type: ignore[arg-type]
    problem = replace(case.problem, phases=phases_list)
    identity = D1[1] if swap_labels else D1[0]
    engine_phases = {aq_s: AQ, org_s: ORG}
    pkg_phases = {AQ: "Aq", ORG: "Org"}

    molar_proj: dict[str, dict[tuple[int, str, str], float]] = {}
    imposed_engine_pairs: dict[str, tuple[tuple[str, str], ...]] = {}

    for basis_name, basis in (("molar", MaterialFlowBasis.molar), ("mass", MaterialFlowBasis.mass)):
        m = p.ConcreteModel()
        m.fs = FlowsheetBlock(dynamic=False)
        m.fs.aq_params = FluidStreamParameters(
            phase="Aq", phase_kind="liquid", flow_basis=basis, components=comps
        )
        m.fs.org_params = FluidStreamParameters(
            phase="Org", phase_kind="liquid", flow_basis=basis, components=comps
        )
        rxn_pkg = (
            mscontactor_reactions(problem, model=case.model, phases=pkg_phases, flow_basis=basis)
            if predeclare
            else None
        )
        if rxn_pkg is not None and basis == MaterialFlowBasis.mass:
            for r in rxn_pkg.reaction_idx:
                coeffs = [v for (rxn, _, _), v in rxn_pkg.reaction_stoichiometry.items() if rxn == r]
                assert abs(fsum(coeffs)) <= 1e-14
                assert fsum(v for v in coeffs if v > 0) == pytest.approx(1.0, rel=1e-14)
                assert fsum(v for v in coeffs if v < 0) == pytest.approx(-1.0, rel=1e-14)

        stream_cfg: dict[str, dict[str, Any]] = {}
        for s in stream_order:
            is_aq = s == aq_s
            stream_cfg[s] = {
                "property_package": m.fs.aq_params if is_aq else m.fs.org_params,
                "has_energy_balance": False,
                "has_pressure_balance": is_aq,
                "flow_direction": FlowDirection.forward if is_aq else FlowDirection.backward,
                "side_streams": [1] if is_aq else None,
            }
        m.fs.unit = unit = MSContactor(
            number_of_finite_elements=2, streams=stream_cfg, heterogeneous_reactions=rxn_pkg
        )
        for s, is_aq in ((aq_s, True), (org_s, False)):
            inlet = getattr(unit, s + "_inlet_state")[0]
            inlet.temperature.fix(T)
            inlet.pressure.fix(1e5)
            for j, amount in case.feed.items():
                frac = AQUEOUS_INLET_SHARE[j]
                n_rate = amount * (frac if is_aq else 1.0 - frac)
                val = n_rate if basis == MaterialFlowBasis.molar else n_rate * mw[j]
                inlet.flow[j].fix(val)
                for st in getattr(unit, s).values():
                    st.flow[j].set_value(val)
        side = getattr(unit, aq_s + "_side_stream_state")[0, 1]
        side.temperature.fix(T)
        side.pressure.set_value(1e5)
        for j, amount in case.feed.items():
            n_side = 0.1 * amount
            side.flow[j].fix(n_side if basis == MaterialFlowBasis.molar else n_side * mw[j])

        # Omit reaction_keys to test automatic full-rank, label-independent row selection.
        adapter = adapt_mscontactor(
            unit,
            model=case.model,
            problem=problem,
            temperature=T,
            counter_ion=D1[3],
            identity_component=identity,
            minimum_gap=0.1,
            engine_phases=engine_phases,
        )
        assert np.linalg.matrix_rank(adapter.stoichiometric_submatrix) == 9
        expected_flow_unit = u.mol / u.s if basis == MaterialFlowBasis.molar else u.kg / u.s
        for ext in unit.heterogeneous_reaction_extent.values():
            assert check_units_equivalent(ext, expected_flow_unit)
        for s in (aq_s, org_s):
            for gen in getattr(unit, s + "_heterogeneous_reactions_generation").values():
                assert check_units_equivalent(gen, expected_flow_unit)

        _solve_coupled(m)
        _assert_square_full_rank(m)
        for st_audit in adapter.audit().values():
            assert st_audit["cold"]["status"] == "same" and st_audit["charge"]["status"] == "passed"
            assert len(st_audit["conserved_outlets"]) == 5
            assert all(c["status"] == "same" for c in st_audit["conserved_outlets"].values())

        imposed_engine_pairs[basis_name] = tuple((engine_phases[s], j) for s, j in adapter.imposed)

        inlets = (getattr(unit, aq_s + "_inlet_state")[0], getattr(unit, org_s + "_inlet_state")[0], side)
        outlets = (getattr(unit, aq_s)[0, 2], getattr(unit, org_s)[0, 1])

        # Element/reaction-invariant conservation (mol/s), charge closure, and total mass closure (kg/s).
        for inv_row in SX_INVENTORIES.values():
            inc = [coef * _mol_flow(st, j, basis, mw) for st in inlets for j, coef in inv_row.items()]
            out = [coef * _mol_flow(st, j, basis, mw) for st in outlets for j, coef in inv_row.items()]
            res = abs(fsum([*inc, *(-v for v in out)]))
            scale = abs(fsum(inc)) or fsum(map(abs, inc + out))
            assert res <= 1e-10 * scale

        m_in_total = fsum(_mass_flow(st, j, basis, mw) for st in inlets for j in D1)
        m_out_total = fsum(_mass_flow(st, j, basis, mw) for st in outlets for j in D1)
        assert abs(m_out_total - m_in_total) <= 1e-10 * m_in_total

        z = case.model.parameters.charge_numbers
        for s in (aq_s, org_s):
            for st in getattr(unit, s).values():
                flows = [_mol_flow(st, j, basis, mw) for j in D1]
                q_net = abs(fsum(zi * ni for zi, ni in zip(z, flows, strict=True)))
                q_abs = fsum(abs(zi) * ni for zi, ni in zip(z, flows, strict=True))
                assert q_net <= 1e-10 * q_abs

        total_in_mol = fsum(_mol_flow(st, j, basis, mw) for st in inlets for j in D1)
        proj: dict[tuple[int, str, str], float] = {}
        for e in (1, 2):
            aq_in = inlets[0] if e == 1 else getattr(unit, aq_s)[0, 1]
            org_in = inlets[1] if e == 2 else getattr(unit, org_s)[0, 2]
            stage_feed = {
                j: _mol_flow(aq_in, j, basis, mw)
                + _mol_flow(org_in, j, basis, mw)
                + (_mol_flow(side, j, basis, mw) if e == 1 else 0.0)
                for j in D1
            }
            direct = eq.solve_equilibrium(case.model, replace(problem, feed=eq.Amounts(stage_feed)))
            assert direct.success and direct.phase_count == 2
            aq_idx = 1 if swap_labels else 0
            org_idx = 0 if swap_labels else 1
            for eng_p, s_name, p_idx in ((AQ, aq_s, aq_idx), (ORG, org_s, org_idx)):
                st_out = getattr(unit, s_name)[0, e]
                x = direct.phase_mole_fractions(p_idx)
                stage = adapter.stages[0, e]
                q = stage.Q_a if eng_p == AQ else stage.Q_o
                rho = direct.molar_densities[p_idx]
                assert p.value(q) == pytest.approx(direct.amounts[p_idx] / rho, rel=1e-8, abs=0)
                assert p.value(stage.mass_density[s_name]) == pytest.approx(
                    rho * np.dot(x, case.model.parameters.molar_masses), rel=1e-8
                )
                for k_idx, j in enumerate(D1):
                    expected = direct.amounts[p_idx] * x[k_idx]
                    got = _mol_flow(st_out, j, basis, mw)
                    _assert_amount_parity(got, expected, total_in_mol)
                    proj[e, eng_p, j] = got
        molar_proj[basis_name] = proj

    # Imposed Engine (phase, species) selection is identical across bases and swapped labels.
    expected_imposed = (
        tuple((ORG, j) for j in D1)
        + ((AQ, "hydrogen-cation"), (AQ, "hydroxide-anion"))
    )
    assert imposed_engine_pairs["molar"] == expected_imposed
    assert imposed_engine_pairs["mass"] == expected_imposed
    for key, n_ref in molar_proj["molar"].items():
        _assert_amount_parity(molar_proj["mass"][key], n_ref, 1.1)


def test_isothermal_reactive_vl_mea_stage_handoff_for_p8() -> None:
    """Isothermal reactive VL witness on the vendored MEA record (9 liquid species, 3 vapor neutrals, 5 reactions)."""
    model, target = mea_reference()
    prob = target(R_Q0)
    direct = eq.solve_equilibrium(model, prob)
    assert direct.success and direct.phase_count == 2

    m = p.ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.liq_params = FluidStreamParameters(phase="Liq", phase_kind="liquid", components=MEA)
    m.fs.vap_params = FluidStreamParameters(phase="Vap", phase_kind="vapor", components=MEA[:3])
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
    # Split the R_Q0 inventory between incoming liquid and vapor streams.
    liq_feed = {"carbon-dioxide": 0.258, "monoethanolamine": 0.995, "water": 7.429776437398854}
    vap_feed = {"carbon-dioxide": 0.100, "monoethanolamine": 0.005, "water": 0.500}
    for s, feed_dict, p_idx in (("liquid", liq_feed, 0), ("vapor", vap_feed, 1)):
        inlet = getattr(unit, s + "_inlet_state")[0]
        inlet.temperature.fix(R_Q0[0])
        inlet.pressure.fix(R_Q0[1])
        out = getattr(unit, s)[0, 1]
        x = direct.phase_mole_fractions(p_idx)
        for j in getattr(unit, s).component_list:
            inlet.flow[j].fix(feed_dict.get(j, 0.0))
            out.flow[j].set_value(direct.amounts[p_idx] * x[MEA.index(j)])

    m.fs.delta_t = p.Var(units=u.K)
    m.fs.delta_t.fix(-0.01)
    adapter = adapt_mscontactor(
        unit,
        model=model,
        problem=prob,
        temperature=R_Q0[0] * u.K + m.fs.delta_t,
        counter_ion=OH,
        identity_component=AMINE,
        minimum_gap=0.01,
        engine_phases={"liquid": "L", "vapor": "V"},
    )
    # 3 shared volatile transfers + 5 independent liquid reactions = 8 imposed rows, 4 conserved outlets.
    assert len(adapter.imposed) == 8
    assert np.linalg.matrix_rank(adapter.stoichiometric_submatrix) == 8

    # Release the specification after attachment, holding outlet temperatures still. The vapor CO2
    # row is outlet minus equilibrium flow, so its slope is the negative direct slope.
    m.fs.delta_t.unfix()
    m.fs.target = p.Constraint(expr=m.fs.delta_t == 0 * u.K)
    row = adapter.stages[0, 1].equilibrium.output_constraints["phase_comp_amount", ("V", MEA[0])]
    jac, nlp = iscale.get_jacobian(m, scaled=False)
    (i,) = nlp.get_constraint_indices([row])
    (j,) = nlp.get_primal_indices([m.fs.delta_t])
    h = 0.001  # K, centered inside the working interval
    flows = []
    for shift in (h, -h):
        perturbed = eq.solve_equilibrium(model, replace(prob, T=R_Q0[0] + p.value(m.fs.delta_t) + shift))
        assert perturbed.success, perturbed.message
        flows.append(perturbed.amounts[1] * perturbed.phase_mole_fractions(1)[0])
    direct_slope = (flows[0] - flows[1]) / (2 * h)
    print("Vapor CO2 temperature derivative, direct difference", -jac[i, j], direct_slope)
    assert -jac[i, j] == pytest.approx(direct_slope, rel=1e-6, abs=0)

    _solve_coupled(m)
    _assert_square_full_rank(m)

    total_in = sum(liq_feed.values()) + sum(vap_feed.values())
    for p_idx, s in ((0, "liquid"), (1, "vapor")):
        st = getattr(unit, s)[0, 1]
        assert p.value(st.temperature) == pytest.approx(R_Q0[0], abs=1e-8)
        x = direct.phase_mole_fractions(p_idx)
        for j in st.component_list:
            _assert_amount_parity(float(p.value(st.flow[j])), direct.amounts[p_idx] * x[MEA.index(j)], total_in)
    for inv in MEA_INVENTORIES.values():
        inc = sum(coef * (liq_feed.get(j, 0.0) + vap_feed.get(j, 0.0)) for j, coef in inv.items())
        out = sum(
            coef * float(p.value(getattr(unit, s)[0, 1].flow[j]))
            for s in ("liquid", "vapor")
            for j, coef in inv.items()
            if j in getattr(unit, s).component_list
        )
        assert abs(out - inc) <= 1e-10 * inc


def test_missing_mass_wrong_support_and_p8_boundary_refusals() -> None:
    """Refuse missing species masses, conflicting masses, wrong supports/kinds, and P8-deferred energy cases."""
    # 1. Missing ionic molar masses on Held 2014 in mass basis.
    nacl_model = engine.Mixture(engine.Parameters.from_packets(packet_root(), [("held-2014-strategy2/1", NACL)]))
    nacl_prob = eq.Problem(
        T=298.15,
        P=2800.0,
        feed=eq.Amounts({"water": 10.0, "sodium-cation": 0.3, "chloride-anion": 0.3}),
        phases=[
            eq.Phase("liquid", kind="liquid", support=NACL, composition_guess=(0.90, 0.05, 0.05)),
            eq.Phase("vapor", kind="vapor", support=("water",), composition_guess=(1.0,)),
        ],
    )

    # Pyomo holds weak parent links. Keep each flowsheet alive through adapter admission.
    models = []

    def make_nacl_unit(
        *,
        flow_basis: Any = MaterialFlowBasis.mass,
        liq_mw: dict[str, float] | None = None,
        vap_mw: dict[str, float] | None = None,
        vap_kind: str = "vapor",
        vap_comps: tuple[str, ...] = ("water",),
    ) -> Any:
        m = p.ConcreteModel()
        m.fs = FlowsheetBlock(dynamic=False)
        m.fs.lp = FluidStreamParameters(
            phase="Liq", phase_kind="liquid", flow_basis=flow_basis, components=NACL, mw_data=liq_mw
        )
        m.fs.vp = FluidStreamParameters(
            phase="Vap", phase_kind=vap_kind, flow_basis=flow_basis, components=vap_comps, mw_data=vap_mw
        )
        m.fs.unit = MSContactor(
            number_of_finite_elements=1,
            streams={
                "liquid": {
                    "property_package": m.fs.lp,
                    "has_energy_balance": False,
                    "has_pressure_balance": True,
                },
                "vapor": {
                    "property_package": m.fs.vp,
                    "has_energy_balance": False,
                    "has_pressure_balance": False,
                    "flow_direction": FlowDirection.backward,
                },
            },
        )
        models.append(m)
        return m.fs.unit

    with pytest.raises(ValueError, match="Missing molar mass for sodium-cation"):
        adapt_mscontactor(
            make_nacl_unit(),
            model=nacl_model,
            problem=nacl_prob,
            temperature=298.15,
            identity_component="sodium-cation",
            counter_ion="chloride-anion",
        )

    # 2. Conflicting water molar mass across streams or between molar_masses and stream mw_comp.
    with pytest.raises(ValueError, match="conflicting molar masses for water"):
        adapt_mscontactor(
            make_nacl_unit(
                liq_mw={"water": 0.018, **ION_MASSES},
                vap_mw={"water": 0.01801528},
            ),
            model=nacl_model,
            problem=nacl_prob,
            temperature=298.15,
            identity_component="sodium-cation",
            counter_ion="chloride-anion",
        )
    with pytest.raises(ValueError, match="conflicts with stream mw_comp"):
        adapt_mscontactor(
            make_nacl_unit(
                liq_mw={"water": 0.018, **ION_MASSES},
                vap_mw={"water": 0.018},
            ),
            model=nacl_model,
            problem=nacl_prob,
            temperature=298.15,
            identity_component="sodium-cation",
            counter_ion="chloride-anion",
            molar_masses={"water": 0.01801528},
        )
    with pytest.raises(ValueError, match="Specify either streams or aqueous and organic"):
        adapt_mscontactor(
            make_nacl_unit(flow_basis=MaterialFlowBasis.molar),
            model=nacl_model,
            problem=nacl_prob,
            temperature=298.15,
            identity_component="sodium-cation",
            counter_ion="chloride-anion",
            streams=("liquid", "vapor"),
            aqueous="liquid",
        )

    # 3. Wrong IDAES phase kind (LiquidPhase stream mapped onto declared vapor phase).
    with pytest.raises(ValueError, match="does not match declared vapor phase"):
        adapt_mscontactor(
            make_nacl_unit(flow_basis=MaterialFlowBasis.molar, vap_kind="liquid"),
            model=nacl_model,
            problem=nacl_prob,
            temperature=298.15,
            identity_component="sodium-cation",
            counter_ion="chloride-anion",
        )

    # 4. Wrong stream component support (extra ion on vapor stream vs water-only vapor support).
    with pytest.raises(ValueError, match="components must map one-to-one onto its declared vapor support"):
        adapt_mscontactor(
            make_nacl_unit(flow_basis=MaterialFlowBasis.molar, vap_comps=("water", "sodium-cation")),
            model=nacl_model,
            problem=nacl_prob,
            temperature=298.15,
            identity_component="sodium-cation",
            counter_ion="chloride-anion",
        )

    # 5. Charged species declared in Engine vapor phase support.
    charged_vap_prob = replace(
        nacl_prob,
        phases=[
            eq.Phase("liquid", kind="liquid", support=NACL),
            eq.Phase("vapor", kind="vapor", support=NACL),
        ],
    )
    with pytest.raises(ValueError, match="Vapor phase 'vapor' support cannot contain charged species"):
        adapt_mscontactor(
            make_nacl_unit(flow_basis=MaterialFlowBasis.molar, vap_comps=NACL),
            model=nacl_model,
            problem=charged_vap_prob,
            temperature=298.15,
            identity_component="sodium-cation",
            counter_ion="chloride-anion",
        )

    # 6. Two vapor phases (VV) and reaction species outside declared supports.
    vv_prob = replace(
        nacl_prob,
        phases=[
            eq.Phase("v1", kind="vapor", support=("water",)),
            eq.Phase("v2", kind="vapor", support=("water",)),
        ],
    )
    with pytest.raises(ValueError, match="liquid-liquid or vapor-liquid"):
        mscontactor_reactions(vv_prob)

    bad_rxn_prob = replace(
        nacl_prob,
        phases=[
            eq.Phase("l1", kind="liquid", support=("water",)),
            eq.Phase("v1", kind="vapor", support=("water",)),
        ],
        reactions=[eq.Reaction({"water": -1, "outside-species": 1}, equilibrium_constant=1.0, name="bad")],
    )
    with pytest.raises(ValueError, match="not in any declared phase support"):
        mscontactor_reactions(bad_rxn_prob)

    # 7. Molar reaction package passed to a mass-flow MSContactor is rejected before stage assembly.
    rxn_case = reacting()
    m_mismatch = p.ConcreteModel()
    m_mismatch.fs = FlowsheetBlock(dynamic=False)
    m_mismatch.fs.ap = FluidStreamParameters(phase="Aq", flow_basis=MaterialFlowBasis.mass, components=D1)
    m_mismatch.fs.op = FluidStreamParameters(phase="Org", flow_basis=MaterialFlowBasis.mass, components=D1)
    molar_pkg = mscontactor_reactions(rxn_case.problem, phases={AQ: "Aq", ORG: "Org"})
    m_mismatch.fs.unit = MSContactor(
        number_of_finite_elements=1,
        streams={
            AQ: {"property_package": m_mismatch.fs.ap, "has_energy_balance": False, "has_pressure_balance": True},
            ORG: {
                "property_package": m_mismatch.fs.op,
                "has_energy_balance": False,
                "has_pressure_balance": False,
                "flow_direction": FlowDirection.backward,
            },
        },
        heterogeneous_reactions=molar_pkg,
    )
    with pytest.raises(ValueError, match="heterogeneous reaction package generated from this Problem and flow basis"):
        adapt_mscontactor(
            m_mismatch.fs.unit,
            model=rxn_case.model,
            problem=rxn_case.problem,
            temperature=T,
            counter_ion=D1[3],
            identity_component=D1[0],
        )

    # 8. P8 energy boundary: incompatible reactive LL package, missing mass-basis species mass, and missing VL thermochemistry.
    seeded_nacl = make_nacl_unit(flow_basis=MaterialFlowBasis.molar)
    for s, comp_flows in (("liquid", {"water": 8.0, "sodium-cation": 0.3, "chloride-anion": 0.3}), ("vapor", {"water": 2.0})):
        st_in = getattr(seeded_nacl, s + "_inlet_state")[0]
        st_in.temperature.fix(298.15)
        st_in.pressure.fix(2800.0)
        for k, v in comp_flows.items():
            st_in.flow[k].fix(v)
    with pytest.raises(RuntimeError, match="missing_thermochemistry"):
        adapt_mscontactor(
            seeded_nacl,
            model=nacl_model,
            problem=nacl_prob,
            temperature=298.15,
            identity_component="sodium-cation",
            counter_ion="chloride-anion",
            energy=True,
        )
    with pytest.raises(ValueError, match="Missing molar mass for sodium-cation"):
        adapt_mscontactor(
            make_nacl_unit(flow_basis=MaterialFlowBasis.mass),
            model=nacl_model,
            problem=nacl_prob,
            temperature=298.15,
            identity_component="sodium-cation",
            counter_ion="chloride-anion",
            energy=True,
        )
    reason = "heterogeneous reaction package" if caps.supports_phase_enthalpy() else r"nonreactive stages only.*S4c-2"
    with pytest.raises(ValueError, match=reason):
        adapt_mscontactor(
            m_mismatch.fs.unit,
            model=rxn_case.model,
            problem=rxn_case.problem,
            temperature=T,
            counter_ion=D1[3],
            identity_component=D1[0],
            energy=True,
        )


def test_reactive_mass_consistency_refusal_and_consistent_mass_closure() -> None:
    """Reject sub-1e-4 reactive mass-table mismatches before building; close mass to 1e-12 with consistent masses."""
    rxn_case = reacting()
    d1_mw = dict(zip(D1, rxn_case.model.parameters.molar_masses, strict=True))

    def make_d1_mass_unit(mw_data: dict[str, float] | None = None) -> Any:
        m = p.ConcreteModel()
        m.fs = FlowsheetBlock(dynamic=False)
        m.fs.ap = FluidStreamParameters(phase="Aq", flow_basis=MaterialFlowBasis.mass, components=D1, mw_data=mw_data)
        m.fs.op = FluidStreamParameters(phase="Org", flow_basis=MaterialFlowBasis.mass, components=D1, mw_data=mw_data)
        m.fs.unit = MSContactor(
            number_of_finite_elements=1,
            streams={
                AQ: {"property_package": m.fs.ap, "has_energy_balance": False, "has_pressure_balance": True},
                ORG: {
                    "property_package": m.fs.op,
                    "has_energy_balance": False,
                    "has_pressure_balance": False,
                    "flow_direction": FlowDirection.backward,
                },
            },
        )
        return m.fs.unit

    # Sub-1e-4 D1 acetic-acid perturbation (+9e-5 relative, |ΔM|/turnover ≈ 9e-5) and near-threshold (+2e-12 relative)
    # both fail before building equilibrium stages or reaction extents.
    for rel_shift in (9e-5, 2e-12):
        perturbed = dict(d1_mw)
        perturbed["acetic-acid"] = d1_mw["acetic-acid"] * (1.0 + rel_shift)
        with pytest.raises(ValueError, match="does not conserve mass"):
            mscontactor_reactions(
                rxn_case.problem,
                model=rxn_case.model,
                flow_basis=MaterialFlowBasis.mass,
                molar_masses=perturbed,
            )
        unit_pert = make_d1_mass_unit(mw_data=perturbed)
        with pytest.raises(ValueError, match="does not conserve mass"):
            adapt_mscontactor(
                unit_pert,
                model=rxn_case.model,
                problem=rxn_case.problem,
                temperature=T,
                counter_ion=D1[3],
                identity_component=D1[0],
            )
        assert not hasattr(unit_pert, "equilibrium_stages")
        assert not hasattr(unit_pert, "heterogeneous_reaction_extent")

    # Rounded vendored MEA packet masses (|ΔM|/turnover = 1.24e-5..6.59e-5) are rejected on mass basis unless
    # the caller supplies mass-consistent species molar masses.
    mea_model, mea_target = mea_reference()
    mea_prob = mea_target(R_Q0)
    with pytest.raises(ValueError, match="does not conserve mass"):
        mscontactor_reactions(mea_prob, model=mea_model, flow_basis=MaterialFlowBasis.mass)

    def make_mea_mass_model() -> Any:
        m = p.ConcreteModel()
        m.fs = FlowsheetBlock(dynamic=False)
        m.fs.lp = FluidStreamParameters(
            phase="Liq", phase_kind="liquid", flow_basis=MaterialFlowBasis.mass, components=MEA
        )
        m.fs.vp = FluidStreamParameters(
            phase="Vap", phase_kind="vapor", flow_basis=MaterialFlowBasis.mass, components=MEA[:3]
        )
        m.fs.unit = MSContactor(
            number_of_finite_elements=1,
            streams={
                "liquid": {
                    "property_package": m.fs.lp,
                    "has_energy_balance": False,
                    "has_pressure_balance": True,
                    "flow_direction": FlowDirection.forward,
                },
                "vapor": {
                    "property_package": m.fs.vp,
                    "has_energy_balance": False,
                    "has_pressure_balance": False,
                    "flow_direction": FlowDirection.backward,
                },
            },
        )
        return m

    m_rounded = make_mea_mass_model()
    with pytest.raises(ValueError, match="does not conserve mass"):
        adapt_mscontactor(
            m_rounded.fs.unit,
            model=mea_model,
            problem=mea_prob,
            temperature=R_Q0[0],
            counter_ion=OH,
            identity_component=AMINE,
            minimum_gap=0.01,
            engine_phases={"liquid": "L", "vapor": "V"},
        )
    assert not hasattr(m_rounded.fs.unit, "equilibrium_stages")
    assert not hasattr(m_rounded.fs.unit, "heterogeneous_reaction_extent")

    # Positive closure evidence: supplying atomic-weight-consistent molar_masses (preserving water = 0.01801528 kg/mol)
    # closes total mass and conserved inventories to 1e-12 with native equilibrium parity.
    consistent_mea_mw = consistent_mea_masses()
    direct = eq.solve_equilibrium(mea_model, mea_prob)
    assert direct.success and direct.phase_count == 2

    m_consistent = make_mea_mass_model()
    unit_ok = m_consistent.fs.unit
    liq_feed = {"carbon-dioxide": 0.258, "monoethanolamine": 0.995, "water": 7.429776437398854}
    vap_feed = {"carbon-dioxide": 0.100, "monoethanolamine": 0.005, "water": 0.500}
    for s, feed_dict, p_idx in (("liquid", liq_feed, 0), ("vapor", vap_feed, 1)):
        inlet = getattr(unit_ok, s + "_inlet_state")[0]
        inlet.temperature.fix(R_Q0[0])
        inlet.pressure.fix(R_Q0[1])
        out = getattr(unit_ok, s)[0, 1]
        x = direct.phase_mole_fractions(p_idx)
        for j in getattr(unit_ok, s).component_list:
            inlet.flow[j].fix(feed_dict.get(j, 0.0) * consistent_mea_mw[j])
            out.flow[j].set_value(direct.amounts[p_idx] * x[MEA.index(j)] * consistent_mea_mw[j])

    adapter = adapt_mscontactor(
        unit_ok,
        model=mea_model,
        problem=mea_prob,
        temperature=R_Q0[0],
        counter_ion=OH,
        identity_component=AMINE,
        minimum_gap=0.01,
        engine_phases={"liquid": "L", "vapor": "V"},
        molar_masses=consistent_mea_mw,
    )
    _solve_coupled(m_consistent)
    _assert_square_full_rank(m_consistent)
    audit = adapter.audit()[0, 1]
    assert audit["cold"]["status"] == "same" and audit["charge"]["status"] == "passed"
    assert all(c["status"] == "same" for c in audit["conserved_outlets"].values())

    m_in = fsum(
        float(p.value(getattr(unit_ok, s + "_inlet_state")[0].flow[j]))
        for s in ("liquid", "vapor")
        for j in getattr(unit_ok, s).component_list
    )
    m_out = fsum(
        float(p.value(getattr(unit_ok, s)[0, 1].flow[j]))
        for s in ("liquid", "vapor")
        for j in getattr(unit_ok, s).component_list
    )
    assert abs(m_out - m_in) <= 1e-12 * m_in

    total_in_mol = fsum(liq_feed.values()) + fsum(vap_feed.values())
    for p_idx, s in ((0, "liquid"), (1, "vapor")):
        st = getattr(unit_ok, s)[0, 1]
        x = direct.phase_mole_fractions(p_idx)
        for j in st.component_list:
            got_mol = float(p.value(st.flow[j])) / consistent_mea_mw[j]
            _assert_amount_parity(got_mol, direct.amounts[p_idx] * x[MEA.index(j)], total_in_mol)
    for inv in MEA_INVENTORIES.values():
        inc = fsum(coef * (liq_feed.get(j, 0.0) + vap_feed.get(j, 0.0)) for j, coef in inv.items())
        out_inv = fsum(
            coef * float(p.value(getattr(unit_ok, s)[0, 1].flow[j])) / consistent_mea_mw[j]
            for s in ("liquid", "vapor")
            for j, coef in inv.items()
            if j in getattr(unit_ok, s).component_list
        )
        assert abs(out_inv - inc) <= 1e-12 * inc


def test_explicit_reaction_key_pair_ownership_and_refusals() -> None:
    """Honor explicit (stream, species) reaction_keys by shifting shared-species transfer to the other port."""
    case = reacting()
    mw = dict(zip(D1, case.model.parameters.molar_masses, strict=True))
    explicit_keys: dict[str | int, str | tuple[str, str]] = {
        "HAc": ("organic", "hydrogen-cation"),
        "H2O": ("aqueous", "hydroxide-anion"),
    }

    def build_d1_cascade(elements: int, basis: Any) -> Any:
        m = p.ConcreteModel()
        m.fs = FlowsheetBlock(dynamic=False)
        m.fs.ap = FluidStreamParameters(phase="Aq", flow_basis=basis, components=D1)
        m.fs.op = FluidStreamParameters(phase="Org", flow_basis=basis, components=D1)
        m.fs.unit = unit = MSContactor(
            number_of_finite_elements=elements,
            streams={
                AQ: {
                    "property_package": m.fs.ap,
                    "has_energy_balance": False,
                    "has_pressure_balance": True,
                    "flow_direction": FlowDirection.forward,
                },
                ORG: {
                    "property_package": m.fs.op,
                    "has_energy_balance": False,
                    "has_pressure_balance": False,
                    "flow_direction": FlowDirection.backward,
                },
            },
        )
        for s, is_aq in ((AQ, True), (ORG, False)):
            inlet = getattr(unit, s + "_inlet_state")[0]
            inlet.temperature.fix(T)
            inlet.pressure.fix(1e5)
            for j, amount in case.feed.items():
                frac = AQUEOUS_INLET_SHARE[j]
                n_rate = amount * (frac if is_aq else 1.0 - frac)
                val = n_rate if basis == MaterialFlowBasis.molar else n_rate * mw[j]
                inlet.flow[j].fix(val)
                for st in getattr(unit, s).values():
                    st.flow[j].set_value(val)
        return m

    expected_transfers = tuple(
        (AQ if j == "hydrogen-cation" else ORG, j) for j in D1
    )
    expected_imposed = expected_transfers + (("organic", "hydrogen-cation"), ("aqueous", "hydroxide-anion"))
    projections: dict[str, dict[tuple[int, str, str], float]] = {}

    for basis_name, basis in (("molar", MaterialFlowBasis.molar), ("mass", MaterialFlowBasis.mass)):
        m = build_d1_cascade(2, basis)
        unit = m.fs.unit
        adapter = adapt_mscontactor(
            unit,
            model=case.model,
            problem=case.problem,
            temperature=T,
            counter_ion=D1[3],
            identity_component=D1[0],
            minimum_gap=0.1,
            reaction_keys=explicit_keys,
        )
        assert adapter.imposed == expected_imposed
        assert np.linalg.matrix_rank(adapter.stoichiometric_submatrix) == 9

        _solve_coupled(m)
        _assert_square_full_rank(m)
        for st_audit in adapter.audit().values():
            assert st_audit["cold"]["status"] == "same" and st_audit["charge"]["status"] == "passed"
            assert st_audit["stability"]["status"] == "none found (not a certificate)"
            assert len(st_audit["conserved_outlets"]) == 5
            assert all(c["status"] == "same" for c in st_audit["conserved_outlets"].values())

        inlets = (unit.aqueous_inlet_state[0], unit.organic_inlet_state[0])
        outlets = (unit.aqueous[0, 2], unit.organic[0, 1])
        for inv_row in SX_INVENTORIES.values():
            inc = [coef * _mol_flow(st, j, basis, mw) for st in inlets for j, coef in inv_row.items()]
            out = [coef * _mol_flow(st, j, basis, mw) for st in outlets for j, coef in inv_row.items()]
            res = abs(fsum([*inc, *(-v for v in out)]))
            scale = abs(fsum(inc)) or fsum(map(abs, inc + out))
            assert res <= 1e-12 * scale

        m_in = fsum(_mass_flow(st, j, basis, mw) for st in inlets for j in D1)
        m_out = fsum(_mass_flow(st, j, basis, mw) for st in outlets for j in D1)
        assert abs(m_out - m_in) <= 1e-12 * m_in

        z = case.model.parameters.charge_numbers
        for s in (AQ, ORG):
            for st in getattr(unit, s).values():
                flows = [_mol_flow(st, j, basis, mw) for j in D1]
                q_net = abs(fsum(zi * ni for zi, ni in zip(z, flows, strict=True)))
                q_abs = fsum(abs(zi) * ni for zi, ni in zip(z, flows, strict=True))
                assert q_net <= 1e-12 * q_abs

        total_in_mol = fsum(_mol_flow(st, j, basis, mw) for st in inlets for j in D1)
        proj: dict[tuple[int, str, str], float] = {}
        for e in (1, 2):
            aq_in = inlets[0] if e == 1 else unit.aqueous[0, 1]
            org_in = inlets[1] if e == 2 else unit.organic[0, 2]
            stage_feed = {j: _mol_flow(aq_in, j, basis, mw) + _mol_flow(org_in, j, basis, mw) for j in D1}
            direct = eq.solve_equilibrium(case.model, replace(case.problem, feed=eq.Amounts(stage_feed)))
            assert direct.success and direct.phase_count == 2
            for p_idx, s_name in ((0, AQ), (1, ORG)):
                st_out = getattr(unit, s_name)[0, e]
                x = direct.phase_mole_fractions(p_idx)
                for k_idx, j in enumerate(D1):
                    got = _mol_flow(st_out, j, basis, mw)
                    _assert_amount_parity(got, direct.amounts[p_idx] * x[k_idx], total_in_mol)
                    proj[e, s_name, j] = got
        projections[basis_name] = proj

    for key, n_ref in projections["molar"].items():
        _assert_amount_parity(projections["mass"][key], n_ref, 1.0)

    # Partial explicit secondary key leaves remaining reaction to automatic selection without touching used ports.
    m_partial = build_d1_cascade(1, MaterialFlowBasis.molar)
    partial_adapter = adapt_mscontactor(
        m_partial.fs.unit,
        model=case.model,
        problem=case.problem,
        temperature=T,
        counter_ion=D1[3],
        identity_component=D1[0],
        minimum_gap=0.1,
        reaction_keys={"HAc": ("organic", "hydrogen-cation")},
    )
    assert partial_adapter.imposed == expected_imposed
    assert np.linalg.matrix_rank(partial_adapter.stoichiometric_submatrix) == 9

    # True duplicate, shared-species port conflicts, singular spectators, and non-participating keys still fail.
    bad_cases: tuple[tuple[dict[str | int, str | tuple[str, str]], str], ...] = (
        (
            {"HAc": ("organic", "hydrogen-cation"), "H2O": ("organic", "hydrogen-cation")},
            "Repeated reaction key",
        ),
        (
            {"HAc": ("organic", "hydrogen-cation"), "H2O": ("aqueous", "hydrogen-cation")},
            "Conflicting reaction keys on shared species 'hydrogen-cation'",
        ),
        (
            {"HAc": ("organic", "hydrogen-cation"), "H2O": "hydrogen-cation"},
            "Conflicting reaction keys on shared species 'hydrogen-cation'",
        ),
        (
            {"HAc": ("organic", "sodium-cation"), "H2O": ("aqueous", "hydroxide-anion")},
            "Singular imposed stoichiometric submatrix",
        ),
        (
            {"HAc": ("organic", "water"), "H2O": ("aqueous", "hydrogen-cation")},
            "Reaction key water does not participate in HAc",
        ),
    )
    for bad_keys, pattern in bad_cases:
        m_bad = build_d1_cascade(1, MaterialFlowBasis.molar)
        with pytest.raises(ValueError, match=pattern):
            adapt_mscontactor(
                m_bad.fs.unit,
                model=case.model,
                problem=case.problem,
                temperature=T,
                counter_ion=D1[3],
                identity_component=D1[0],
                minimum_gap=0.1,
                reaction_keys=bad_keys,
            )
        assert not hasattr(m_bad.fs.unit, "equilibrium_stages")
