"""Design v3 S4b: Engine activities reported on a PrOMMiS 1.1.0 IonExchangeMultiComp inlet."""

import json
import math
from pathlib import Path
from typing import Any

import epcsaft as engine
import pyomo.environ as p  # type: ignore[import-untyped]
import pytest
from engine_inputs import packet_root, raw_ln_activity

pytest.importorskip("prommis")
import prommis.ion_exchange as prommis_ix  # type: ignore[import-untyped]
from idaes.core import FlowsheetBlock  # type: ignore[import-untyped]
from idaes.core.util.model_statistics import degrees_of_freedom  # type: ignore[import-untyped]
from idaes.core.util.scaling import calculate_scaling_factors  # type: ignore[import-untyped]
from prommis.ion_exchange.ion_exchange_multicomponent import (  # type: ignore[import-untyped]
    IonExchangeMultiComp,
)
from pyomo.core.expr.visitor import identify_variables  # type: ignore[import-untyped]
from watertap.core.solvers import get_solver  # type: ignore[import-untyped]
from watertap.property_models.multicomp_aq_sol_prop_pack import (  # type: ignore[import-untyped]
    MCASParameterBlock,
)

from epcsaft_pse.prommis import adapt_ion_exchange

W, LI, NA, CL = "water", "lithium-cation", "sodium-cation", "chloride-anion"
MODEL = engine.Mixture(engine.Parameters.from_packets(packet_root(), [("held-2014-strategy2/1", (W, LI, NA, CL))]))
SPECIES = {"H2O": W, "Li_+": LI, "Na_+": NA, "Cl_-": CL}
MW = {"H2O": MODEL.parameters.molar_masses[0], "Li_+": 0.006941, "Na_+": 0.02298977, "Cl_-": 0.035453}
DATA = Path(prommis_ix.__file__).parent / "data"
MOLALITY = {"Li_+": 0.05, "Na_+": 0.3, "Cl_-": 0.35}
OUTPUTS: dict[tuple[str, Any], None] = {
    ("water_activity", None): None,
    **{("activity", ion): None for ion in ("Li_+", "Na_+", "Cl_-")},
    ("ln_mean_activity_coefficient", ("Li_+", "Cl_-")): None,
    ("ln_mean_activity_coefficient", ("Na_+", "Cl_-")): None,
    ("ln_activity_ratio", ("Li_+", "Na_+")): None,
}


def build_ix(adapt: bool, **options: Any) -> Any:
    """A Li⁺/Na⁺ cation-exchange column on S950 resin; Cl⁻ is in PrOMMiS's inert_set."""
    m = p.ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.properties = MCASParameterBlock(
        solute_list=list(MOLALITY),
        molar_volume_data={("Liq", ion): 2e-5 for ion in MOLALITY},
        mw_data=MW,
        charge={"Li_+": 1, "Na_+": 1, "Cl_-": -1},
        diffus_calculation="HaydukLaudie",
    )
    m.fs.unit = ix = IonExchangeMultiComp(
        property_package=m.fs.properties,
        regenerant="single_use",
        hazardous_waste=False,
        target_component="Li_+",
        reactive_ions=["Li_+", "Na_+"],
        number_of_trapezoids=30,
        minimum_concentration_trapezoids=1e-3,
        resin_data_path=str(DATA / "resin_data.json"),
        resin="S950",
    )
    assert set(ix.inert_set) == {"H2O", "Cl_-"}
    inlet = ix.process_flow.properties_in[0]
    flow_vol = 1.67e-8  # m³/s
    water = flow_vol * 1000 / MW["H2O"]  # mol/s at 1 kg/L
    inlet.flow_mol_phase_comp["Liq", "H2O"].fix(water)
    for ion, molality in MOLALITY.items():
        inlet.flow_mol_phase_comp["Liq", ion].fix(molality * water * MW["H2O"])
    inlet.temperature.fix(298.15)
    inlet.pressure.fix(1e5)  # P°, where Reference.activity is the γ± oracle
    for name in ("flow_vol_phase", "conc_mass_phase_comp"):
        getattr(inlet, name)
        getattr(ix.process_flow.properties_out[0], name)
    ix.bed_porosity.setub(1)
    ix.number_columns.setlb(0)
    ix.bed_diameter.setlb(0.01)
    ix.bed_depth.setlb(0.01)
    ix.service_flow_rate.setlb(1e-10)
    ix.loading_rate.setlb(1e-16)
    inlet.visc_k_phase["Liq"].setlb(1e-16)
    inlet.flow_vol_phase["Liq"].setlb(1e-16)
    ix.resin_diam.fix(750e-6)
    ix.resin_density.fix(1126.61)
    ix.bed_depth.fix(1)
    ix.bed_diameter.fix(0.015)
    ix.bed_porosity.fix(0.8)
    ix.number_columns.fix(1)
    ix.number_columns_redundant.fix(1)
    ix.loading_rate.set_value(9.43e-5)
    ix.ebct.set_value(math.pi * 0.0075**2 / flow_vol)
    # PrOMMiS's own Clark fits (La for Li⁺, Dy for Na⁺); the isotherms are not under test.
    fits = json.loads((DATA / "parmest_data.json").read_text())
    for ion, fit in {"Li_+": "La", "Na_+": "Dy"}.items():
        n, k, bv50 = (fits[name][fit] for name in ("freundlich_n", "mass_transfer_coeff", "bv_50"))
        ix.conc_comp_norm_trapezoids[ion, 0].fix(1e-12)
        ix.breakthrough_time_trapezoids[ion, 0].fix(1e-3)
        ix.process_flow.properties_in[0].diffus_phase_comp["Liq", ion].setlb(1e-16)
        ix.bv_50[ion].setlb(1e-3)
        for k_trap in range(1, ix.number_of_trapezoids + 1):
            ix.conc_comp_norm_trapezoids[ion, k_trap].setlb(1e-16)
        ix.freundlich_n[ion].fix(n)
        ix.mass_transfer_coeff[ion].fix(k)
        ix.bv_50[ion].fix(bv50)
        ix.conc_comp_norm_breakthrough[ion].fix(0.99)
    if adapt:
        adapt_ion_exchange(ix, model=MODEL, species=SPECIES, counter_ion="Cl_-", outputs=OUTPUTS, **options)
    for j in SPECIES:
        flow = p.value(inlet.flow_mol_phase_comp["Liq", j])
        m.fs.properties.set_default_scaling("flow_mol_phase_comp", 1 / flow, index=("Liq", j))
    calculate_scaling_factors(m)  # PrOMMiS's unit solve converges at brine flows only when scaled
    return m


def solve(m: Any) -> None:
    m.fs.unit.initialize()
    result = get_solver().solve(m)
    assert result.solver.termination_condition == p.TerminationCondition.optimal


def unit_values(m: Any) -> dict[str, float]:
    return {
        v.name: v.value
        for v in m.fs.unit.component_data_objects(p.Var, descend_into=True)
        if "epcsaft_activity" not in v.name and v.value is not None
    }


def test_invalid_solvent() -> None:
    with pytest.raises(ValueError, match="neutral flowsheet species"):
        build_ix(True, solvent="Li_+")


@pytest.fixture(scope="module", params=[{}, {"solvent": "H2O"}], ids=["inferred", "explicit"])
def solved(request: pytest.FixtureRequest) -> tuple[Any, Any, int, int]:
    baseline, adapted = build_ix(False), build_ix(True, **request.param)
    dof = (degrees_of_freedom(baseline.fs.unit), degrees_of_freedom(adapted.fs.unit))
    solve(baseline)
    solve(adapted)
    return baseline, adapted, *dof


def test_outputs_match_raw_engine(solved: tuple[Any, Any, int, int]) -> None:
    state = solved[1].fs.unit.process_flow.properties_in[0]
    out = {key: p.value(var) for key, var in state.epcsaft_activity.outputs.items()}
    moles = {SPECIES[k]: p.value(state.flow_mol_phase_comp["Liq", k]) for k in ("H2O", "Li_+", "Na_+")}
    moles[CL] = moles[LI] + moles[NA]  # the adapter's eliminated counter-ion; exact electroneutrality
    x = [moles[j] / sum(moles.values()) for j in MODEL.component_ids]
    water = MODEL.reference(298.15, 1e5, solvent_fractions=[1, 0, 0, 0])
    assert out["water_activity", None] == pytest.approx(water.solvent_activity(x=x).solvent_activity, rel=1e-10)
    ln_a = raw_ln_activity(MODEL, 298.15, 1e5, moles)
    for ion in ("Li_+", "Na_+", "Cl_-"):
        assert out["activity", ion] == pytest.approx(math.exp(ln_a[SPECIES[ion]]), rel=1e-10, abs=0)
    assert out["ln_activity_ratio", ("Li_+", "Na_+")] == pytest.approx(ln_a[LI] - ln_a[NA], abs=1e-10, rel=0)
    solutes = [0.0, *(moles[j] / (moles[W] * MW["H2O"]) for j in (LI, NA, CL))]
    for cation in ("Li_+", "Na_+"):
        reference = MODEL.reference(
            298.15, 1e5, solvent_fractions=[1, 0, 0, 0], ions=(SPECIES[cation], CL), stoichiometry=(1, 1)
        )
        molality = solutes[1 + ("Li_+", "Na_+").index(cation)]  # the selected formula's cation
        native = reference.activity(molality=molality, solute_molalities=solutes)
        assert out["ln_mean_activity_coefficient", (cation, "Cl_-")] == pytest.approx(
            native.mean_ionic_log_molality_scale, abs=1e-10, rel=0
        )


def ix_residuals(m: Any) -> dict[str, float]:
    rows = m.fs.unit.component_data_objects(p.Constraint, active=True, descend_into=True)
    return {c.name: p.value(c.body) for c in rows if "epcsaft_activity" not in c.name}


def test_reporting_leaves_the_unit_unchanged(solved: tuple[Any, Any, int, int]) -> None:
    baseline, adapted, dof_baseline, dof_adapted = solved
    assert dof_adapted == dof_baseline == 0
    block = adapted.fs.unit.process_flow.properties_in[0].epcsaft_activity
    # Each Engine row holds only its own output and fixed inlet variables.
    for key, row in block.output_constraints.items():
        free = [v for v in identify_variables(row.body) if not v.fixed]
        assert free == [block.outputs[key]], key
    # The baseline solution solves the adapted unit exactly: every IX residual is bit-identical.
    S0 = unit_values(baseline)
    for v in adapted.fs.unit.component_data_objects(p.Var, descend_into=True):
        if v.name in S0:
            v.set_value(S0[v.name], skip_validation=True)
    block.initialize()
    assert ix_residuals(adapted) == ix_residuals(baseline)
    assert max(abs(p.value(row.body)) for row in block.output_constraints.values()) <= 1e-14
