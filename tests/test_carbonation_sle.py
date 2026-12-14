"""Design v3 S2b: Li2CO3 carbonation SLE on the conserved package, on both IDAES targets.

Oracles: the S1 record (PrOMMiS a2d8904 single-control record and #546 / carbonation-return
fixtures, ``tests/data/prommis_a2d8904_reference.json``) and direct Engine solves.
"""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pyomo.environ as pe  # type: ignore[import-untyped]
import pytest
from carbonation_inputs import SHA256, carbonation_model, reference_solid_mol_kg
from epcsaft.idaes import PropertyExternalFunction, asl_library
from idaes.core import FlowsheetBlock, MomentumBalanceType  # type: ignore[import-untyped]
from idaes.core.util import scaling as iscale  # type: ignore[import-untyped]
from idaes.core.util.diagnostics_tools.diagnostics_toolbox import (  # type: ignore[import-untyped]
    DiagnosticsToolbox,
)
from idaes.core.util.model_statistics import degrees_of_freedom  # type: ignore[import-untyped]
from idaes.models.unit_models import Mixer, Separator  # type: ignore[import-untyped]
from idaes.models.unit_models.mixer import MixingType, MomentumMixingType  # type: ignore[import-untyped]
from idaes.models.unit_models.separator import EnergySplittingType, SplittingType  # type: ignore[import-untyped]
from prommis.precipitate.precipitator import Precipitator  # type: ignore[import-untyped]
from pyomo.core.expr.numeric_expr import ExternalFunctionExpression  # type: ignore[import-untyped]
from pyomo.network import Arc  # type: ignore[import-untyped]
from released_units import (
    FLASH,
    LIQUOR,
    LiquorParameterBlock,
    ProductParameterBlock,
    phase_flash,
)

from epcsaft_pse import (
    MAX_NACL_MOL_KG,
    ConservedEquilibriumParameterBlock,
    SaturationBranchError,
    carbonation_sle,
    check_salt_domain,
    check_saturation_branch,
    get_coupled_cyipopt_solver,
    salt_coordinate,
)
from epcsaft_pse import _capabilities as caps
from epcsaft_pse.equilibrium import compile_record
from epcsaft_pse.properties import ConservedEquilibriumStateData

DATA = Path(__file__).parent / "data"
REF = json.loads((DATA / "prommis_a2d8904_reference.json").read_text())
S1 = REF["results"]["0.2.2"]
T = 343.15
RTOL, ATOL_PER_FEED = 1e-8, 1e-10
PROMMIS_WATER_KG_MOL = REF["definitions"]["nonsx_546"]["water_molar_mass_kg_mol"]  # 0.018016
OUTLETS = {"Liq": "liq_outlet", "Sol": "sol_outlet"}
needs_phase_outlet_map = pytest.mark.xfail(
    not FLASH,
    strict=True,
    raises=ValueError,
    reason="IDAES 2.13.0 Flash has no phase_outlet_map; the pinned ebea0f54 job runs this",
)
FLASH_KINDS = [pytest.param("flash", marks=needs_phase_outlet_map), "routing"]
REACTOR_KINDS = [pytest.param("flash", marks=needs_phase_outlet_map), "precipitator"]


def water_kg_mol() -> float:
    return carbonation_model()[0].parameters.molar_masses[0]


def per_kg(nacl: float, li: float, c: float, kg: float = 1.0, *, chloride: bool = True) -> dict[str, float]:
    """Neutral inventories of ``kg`` Engine water at the given molalities, mol (or mol/s)."""
    flows = {"H2O": kg / water_kg_mol(), "Li": kg * li, "Na": kg * (nacl + 2 * c - li), "C": kg * c}
    return flows | ({"Cl": kg * nacl} if chloride else {})


def within(actual: float, expected: float, atol: float, label: str = "") -> None:
    if expected == 0.0:
        assert actual == 0.0, f"{label}: exact-zero branch, got {actual!r}"
    else:
        assert abs(actual - expected) <= RTOL * abs(expected) + atol, f"{label}: {actual!r} vs {expected!r}"


def flowsheet(*, chloride: bool = True, **changes: Any) -> Any:
    m = pe.ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    model, solid = carbonation_model(chloride)
    m.fs.params = ConservedEquilibriumParameterBlock(**carbonation_sle(model, solid, temperature=T) | changes)
    return m


def states(m: Any, points: list[dict[str, float]]) -> Any:
    m.fs.states = m.fs.params.build_state_block(range(len(points)), has_phase_equilibrium=True, defined_state=True)
    for i, flows in enumerate(points):
        for k, n in flows.items():
            m.fs.states[i].flow_mol_comp[k].fix(n)
    m.fs.states.initialize()
    return m.fs.states


def solid(state: Any) -> float:
    return float(pe.value(state.flow_mol_phase_comp_true["Sol", "Li2CO3"]))


def external_calls(m: Any) -> set[str]:
    """Names of the ASL external functions reachable from active constraints."""
    names: set[str] = set()

    def walk(e: Any) -> None:
        if isinstance(e, ExternalFunctionExpression):
            names.add(e._fcn._function)
        if getattr(e, "is_expression_type", lambda: False)():
            for a in e.args:
                walk(a)

    for c in m.component_data_objects(pe.Constraint, active=True):
        walk(c.body)
    return names


def test_vendored_inputs_match_the_s1_record() -> None:
    import hashlib

    for name, digest in SHA256.items():
        assert hashlib.sha256((DATA / "carbonation" / name).read_bytes()).hexdigest() == digest
    assert REF["prommis"]["carbonation_fit"]["sha256"] == SHA256["343_15_k_wang_zhou_fit.json"]


def test_feed_map_columns_are_neutral_and_round_trip() -> None:
    params = flowsheet().fs.params
    charges = params._charges
    for column in range(len(params._controls)):
        assert sum(charges[j] * row[column] for j, row in zip(params._ids, params._matrix, strict=True)) == 0
    rng = np.random.default_rng(5)
    for _ in range(200):
        kg = float(10 ** rng.uniform(-3, 4))
        li, nacl, c = (float(x) for x in rng.uniform(1e-3, (3, 6, 3)))
        if nacl + 2 * c - li <= 0:
            continue
        flows = per_kg(nacl, li, c, kg)
        controls = params.engine_controls_of(flows)
        assert all(u >= 0 for u in controls)
        species = params.species_amounts(controls)
        assert all(n >= 0 for n in species.values())
        back = params.inventories_of({j: n * flows["H2O"] * water_kg_mol() for j, n in species.items()})
        for k, n in flows.items():
            assert abs(back[k] - n) <= 1e-12 * n, k


def test_build_refuses_a_charged_column_a_misplaced_sodium_and_a_boundary_anchor() -> None:
    model, li2co3 = carbonation_model()
    options = carbonation_sle(model, li2co3, temperature=T)
    charged = {j: list(row) for j, row in options["feed_matrix"].items()}
    charged["sodium-cation"][1] = 0.0  # Li column without the Na+ swap
    with pytest.raises(ValueError, match="column Li carries net charge"):
        flowsheet(feed_matrix=charged)
    with pytest.raises(ValueError, match="Dependent inventory Na may appear only in Sol"):
        flowsheet(dependent_inventories={"Na": "Sol"})
    zero = carbonation_sle(model, li2co3, temperature=T, anchor_mol_kg={"Cl": 0.0})
    if caps.supports_zero_feed_trace():
        m = flowsheet(**zero)
        for i, state in states(m, [per_kg(n, 1.30, 1.15) for n in (0.0, 1.0)]).items():
            expected = S1["reference"]["carbonation"]["reference_feed"]["anchor_1_mol_kg"][str(float(i))]
            within(solid(state), expected, ATOL_PER_FEED * sum(per_kg(float(i), 1.30, 1.15).values()))
    else:
        with pytest.raises(ValueError, match="interior"):
            flowsheet(**zero)


def test_record_anchored_at_zero_nacl_is_refused_off_anchor() -> None:
    """Why the anchor must be interior: an Engine record anchored at Cl = 0 drops chloride."""
    model, li2co3 = carbonation_model()
    options = carbonation_sle(model, li2co3, temperature=T)
    ids = model.component_ids
    matrix = [options["feed_matrix"][j] for j in ids]
    mw = water_kg_mol()
    # PrOMMiS a2d8904 li2co3_solubility.aqueous_problem drops a zero-molality species from support.
    problem = options["problem"]
    (liquid,) = problem.phases
    problem = replace(problem, phases=[replace(liquid, support=[j for j in ids if j != "chloride-anion"])])
    record = compile_record(
        model, problem, options["continuation"], [0.0] * len(ids), matrix,
        [1 / mw, 1.30, 0.0, 1.15], 0, 0.0, warm_start=False,
    )
    m = pe.ConcreteModel()
    m.solid = PropertyExternalFunction(library=str(asl_library()), function="epcsaft_equilibrium_solid_amount")
    with pytest.raises((RuntimeError, ValueError), match="infeasible_inventory"):
        pe.value(m.solid(T, 1e5, 1 / mw, 1.30, 1.0, 1.15, *model.active_parameter_values, record, "0"))


@pytest.mark.parametrize("nacl", [0.0, 1.0, 3.0, 6.0], ids=["nacl0", "nacl1", "nacl3", "nacl6"])
def test_solid_matches_the_s1_single_control_record(nacl: float) -> None:
    expected = S1["reference"]["carbonation"]["reference_feed"]["anchor_1_mol_kg"][str(nacl)]
    flows = per_kg(nacl, 1.30, 1.15, chloride=nacl > 0)
    atol = ATOL_PER_FEED * sum(flows.values())
    if nacl == 0:
        # The shared five-species record gives Cl = 0 as a value on either Engine ...
        m = flowsheet()
        m.fs.probe = m.fs.params.build_state_block([0], has_phase_equilibrium=True, defined_state=True)
        for k, n in (flows | {"Cl": 0.0}).items():
            m.fs.probe[0].flow_mol_comp[k].fix(n)
        value_only = pe.value(m.fs.probe[0].equilibrium._expressions["solid_amount", "Li2CO3"])
        within(value_only, expected, atol, "Cl = 0 value on the shared record")
        # ... and the original structural-zero comparison remains independent of trace support.
        m = flowsheet(chloride=False)
    else:
        m = flowsheet()
    (state,) = states(m, [flows]).values()
    assert state.precipitating
    within(solid(state), expected, atol, f"NaCl {nacl}")


@pytest.mark.parametrize("grid", ["li_grid_fixed_c", "composition_matched"])
@pytest.mark.parametrize("li", ["0.8", "1.0"])
def test_lithium_grids_match_s1(grid: str, li: str) -> None:
    record = S1["reference"]["carbonation"][grid][li]
    assert record["anchor_nacl_mol_kg"] == 1.0
    c = 1.15 if grid == "li_grid_fixed_c" else 0.5 + float(li) / 2
    assert record["c_mol_kg"] == pytest.approx(c, abs=1e-15)
    for chloride, points in ((True, ["1.0", "3.0", "6.0"]), (False, ["0.0"])):
        flows = [per_kg(float(n), float(li), c, chloride=chloride) for n in points]
        solved = states(flowsheet(chloride=chloride), flows)
        for i, n in enumerate(points):
            within(solid(solved[i]), record["solid_mol_kg"][n], ATOL_PER_FEED * sum(flows[i].values()), n)


# --- Square formulation on the pinned Flash and the 2.13.0 Precipitator ---------------------


def precipitator(fs: Any, params: Any) -> Any:
    """PrOMMiS a2d8904 strip_and_carbonation.connect fallback: the split follows an equilibrium state."""
    fs.liquor = LiquorParameterBlock()
    fs.product = ProductParameterBlock()
    fs.reactor = Precipitator(property_package_aqueous=fs.liquor, property_package_precipitate=fs.product)
    fs.equilibrium = params.build_state_block([0], has_phase_equilibrium=True, defined_state=False)
    state = fs.equilibrium[0]
    charge = fs.reactor.cv_aqueous.properties_in[0].flow_mol_comp
    mother = fs.reactor.cv_aqueous.properties_out[0].flow_mol_comp
    for flows in (charge, mother):
        flows["H2O"].setlb(1e-20)  # the Precipitator's concentrations divide by the water volume
    # The equilibrium state's Na enters only its own link.
    fs.link = pe.Constraint(LIQUOR, rule=lambda _, e: state.flow_mol_comp[e] == charge[e])
    fs.precipitation = pe.Constraint(("Li", "C"), rule=lambda _, e: mother[e] == state.flow_mol_phase_comp["Liq", e])
    return state


def seed_precipitator(fs: Any, feed: dict[str, float]) -> None:
    state = fs.equilibrium[0]
    for e, n in feed.items():
        state.flow_mol_comp[e].set_value(n)
        fs.reactor.cv_aqueous.properties_in[0].flow_mol_comp[e].set_value(n)
    fs.equilibrium.initialize()
    for e in LIQUOR:
        liquid = pe.value(state.flow_mol_phase_comp["Liq", e])
        fs.reactor.cv_aqueous.properties_out[0].flow_mol_comp[e].set_value(liquid)
        if e in ("Li", "C"):
            fs.liquor.split[e].set_value(100 * (1 - liquid / feed[e]))
    fs.reactor.precipitate_state_block[0].flow_mol_comp["Li2CO3"].set_value(solid(state))


def scale_flows(m: Any) -> None:
    for v in m.component_data_objects(pe.Var):
        if v.parent_component().local_name == "flow_mol_comp" and iscale.get_scaling_factor(v) is None:
            iscale.set_scaling_factor(v, 1 / abs(v.value) if v.value else 1.0)


def solve(m: Any) -> None:
    pe.assert_optimal_termination(pe.SolverFactory("ipopt").solve(m, options={"tol": 1e-10}))


def assert_square_and_well_conditioned(m: Any) -> float:
    """DOF 0, no structural or numerical warnings, full-rank scaled equality Jacobian."""
    assert degrees_of_freedom(m) == 0
    toolbox = DiagnosticsToolbox(m)
    toolbox.assert_no_structural_warnings()
    toolbox.assert_no_numerical_warnings()
    jacobian, _ = iscale.get_jacobian(m, scaled=True)
    dense = jacobian.toarray()
    assert dense.shape[0] == dense.shape[1] == np.linalg.matrix_rank(dense)
    sigma = np.linalg.svd(dense, compute_uv=False)
    assert sigma[-1] / sigma[0] > 1e-10
    return float(sigma[-1] / sigma[0])


def square_unit(kind: str, feed: dict[str, float]) -> tuple[Any, Any]:
    m = flowsheet()
    fs = m.fs
    if kind == "precipitator":
        precipitator(fs, fs.params)
        for e, n in feed.items():
            fs.reactor.cv_aqueous.properties_in[0].flow_mol_comp[e].fix(n)
        seed_precipitator(fs, feed)
        return m, fs.equilibrium[0]
    fs.reactor = phase_flash(kind, fs.params, OUTLETS, isothermal=True)
    for e, n in feed.items():
        fs.reactor.control_volume.properties_in[0].flow_mol_comp[e].fix(n)
    fs.reactor.initialize()
    return m, fs.reactor.control_volume.properties_out[0]


@pytest.mark.parametrize("kind", REACTOR_KINDS)
def test_square_carbonation_reactor(kind: str) -> None:
    feed = per_kg(3.0, 1.30, 1.15, 10.0)
    m, state = square_unit(kind, feed)
    scale_flows(m)
    solve(m)
    assert_square_and_well_conditioned(m)
    atol = ATOL_PER_FEED * sum(feed.values())
    expected = 10.0 * S1["reference"]["carbonation"]["reference_feed"]["anchor_1_mol_kg"]["3.0"]
    within(solid(state), expected, atol, "solid")
    liquid = (
        {e: pe.value(m.fs.reactor.liq_outlet.flow_mol_comp[0, e]) for e in LIQUOR}
        if kind == "flash"
        else {e: pe.value(m.fs.reactor.aqueous_outlet.flow_mol_comp[0, e]) for e in LIQUOR}
    )
    within(liquid["Na"], liquid["Cl"] + 2 * liquid["C"] - liquid["Li"], atol, "liquid Na closure")
    if kind == "flash":
        assert pe.value(m.fs.reactor.sol_outlet.flow_mol_comp[0, "Na"]) == 0.0
    assert state.audit()["cold"]["status"] == "same"


@pytest.mark.parametrize("kind", FLASH_KINDS)
def test_projected_sodium_term_leaves_the_outlet_sodium_unmatched(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Negative control: the v2 defect (Na flow term from the Engine projection) fails the structural check."""
    monkeypatch.setattr(ConservedEquilibriumStateData, "_dependent_flow", ConservedEquilibriumStateData._projected_flow)
    m = flowsheet()
    m.fs.reactor = phase_flash(kind, m.fs.params, OUTLETS, isothermal=True)
    for e, n in per_kg(3.0, 1.30, 1.15, 10.0).items():
        m.fs.reactor.control_volume.properties_in[0].flow_mol_comp[e].fix(n)
    assert degrees_of_freedom(m) == -1  # the outlet Na variable enters no equation
    with pytest.raises(AssertionError, match="Structural issues found"):
        DiagnosticsToolbox(m).assert_no_structural_warnings()


def routing(li: float, *, nacl: float = 3.0, c: float = 1.15, chloride: bool = True, kg: float = 10.0) -> Any:
    m = flowsheet(chloride=chloride)
    m.fs.reactor = phase_flash("routing", m.fs.params, OUTLETS, isothermal=True)
    for e, n in per_kg(nacl, li, c, kg, chloride=chloride).items():
        m.fs.reactor.control_volume.properties_in[0].flow_mol_comp[e].fix(n)
    return m


def test_feed_charge_error_raises_at_initialize_and_is_audited() -> None:
    m = routing(1.30)
    inlet = m.fs.reactor.control_volume.properties_in[0]
    flows = {e: pe.value(inlet.flow_mol_comp[e]) for e in LIQUOR}
    scale = flows["Li"] + flows["Na"] + flows["Cl"] + 2 * flows["C"]
    inlet.flow_mol_comp["Na"].fix(flows["Na"] + 1e-6 * scale)
    with pytest.raises(ValueError, match="never projected"):
        m.fs.reactor.initialize()
    assert inlet.audit()["charge"]["Na"] == pytest.approx(1e-6 * scale, rel=1e-6)
    assert inlet.flow_mol_comp["Na"].fixed and not m.fs.reactor.control_volume.properties_out[0].flow_mol_comp["Na"].fixed
    inlet.flow_mol_comp["Na"].fix(flows["Na"] * (1 + 1e-13))
    m.fs.reactor.initialize()  # within 1e-10 of the charge scale


def test_live_chloride_trace_and_structural_zero() -> None:
    m = routing(1.30, nacl=0.0)
    if caps.supports_zero_feed_trace():
        m.fs.reactor.initialize()
        state = m.fs.reactor.control_volume.properties_out[0]
        assert pe.value(state.flow_mol_phase_comp["Liq", "Cl"]) == 0
    else:
        with pytest.raises(ValueError, match="tannerpolley/epcsaft#516"):
            m.fs.reactor.initialize()
    m = routing(1.30, nacl=0.0, chloride=False)
    m.fs.reactor.initialize()
    solve(m)
    state = m.fs.reactor.control_volume.properties_out[0]
    expected = 10.0 * S1["reference"]["carbonation"]["reference_feed"]["anchor_1_mol_kg"]["0.0"]
    within(solid(state), expected, ATOL_PER_FEED * sum(per_kg(0.0, 1.3, 1.15, 10.0, chloride=False).values()))
    check_saturation_branch(m)


def test_salinity_admission() -> None:
    assert salt_coordinate(16000.0, 6000.0) == pytest.approx(16000 / 6000)
    assert check_salt_domain(MAX_NACL_MOL_KG) == MAX_NACL_MOL_KG
    for outside in (-1e-12, MAX_NACL_MOL_KG * (1 + 1e-12)):
        with pytest.raises(ValueError, match="outside the carbonation domain"):
            check_salt_domain(outside)
    m = routing(1.30, nacl=6.5)
    with pytest.raises(ValueError, match="outside the carbonation domain"):
        m.fs.reactor.initialize()


def test_undersaturated_branch_has_an_exact_zero_solid_and_no_free_solid_call() -> None:
    m = routing(0.10)
    m.fs.reactor.initialize()
    cv = m.fs.reactor.control_volume
    assert cv.properties_out[0].saturation_index() == pytest.approx(-0.5172465, abs=1e-6)
    assert not any(s.precipitating for s in (cv.properties_in[0], cv.properties_out[0]))
    assert not any(name.startswith("epcsaft_equilibrium") for name in external_calls(m))
    solve(m)
    check_saturation_branch(m)
    feed = per_kg(3.0, 0.10, 1.15, 10.0)
    atol = ATOL_PER_FEED * sum(feed.values())
    assert solid(cv.properties_out[0]) == 0.0
    for e, n in feed.items():
        assert pe.value(m.fs.reactor.sol_outlet.flow_mol_comp[0, e]) == 0.0
        within(pe.value(m.fs.reactor.liq_outlet.flow_mol_comp[0, e]), n, atol, e)


def test_saturated_branch_matches_the_free_solid_record() -> None:
    m = routing(0.13)
    m.fs.reactor.initialize()
    state = m.fs.reactor.control_volume.properties_out[0]
    assert state.saturation_index() == pytest.approx(0.0098571, abs=1e-6)
    assert state.precipitating and "epcsaft_equilibrium_solid_amount" in external_calls(m)
    solve(m)
    check_saturation_branch(m)
    expected = 10.0 * reference_solid_mol_kg(3.0, li=0.13, c=1.15)
    assert 0 < expected < 1e-2
    within(solid(state), expected, ATOL_PER_FEED * sum(per_kg(3.0, 0.13, 1.15, 10.0).values()))


@pytest.mark.parametrize("solver", ["ipopt", "coupled"])
def test_inlet_moved_across_saturation_after_initialize_raises(solver: str) -> None:
    m = routing(0.1293)  # SI ≈ -1e-3: undersaturated
    m.fs.reactor.initialize()
    assert not m.fs.reactor.control_volume.properties_out[0].precipitating
    for e, n in per_kg(3.0, 0.1294, 1.15, 10.0).items():  # SI ≈ +6e-4
        m.fs.reactor.control_volume.properties_in[0].flow_mol_comp[e].fix(n)
    if solver == "ipopt":
        solve(m)
        with pytest.raises(SaturationBranchError, match="Re-initialize"):
            check_saturation_branch(m)
    else:
        with pytest.raises(SaturationBranchError, match="Re-initialize"):
            get_coupled_cyipopt_solver(m, tol=1e-10).solve(m)


# --- Mixer + carbonation recycle loop and the D1 gate ----------------------------------------

D1_CASES = {
    "nonsx-0.8": REF["results"]["0.2.2"]["fixtures"]["idaes-ebea0f54"]["nonsx"]["0.8"],
    "nonsx-1.0": REF["results"]["0.2.2"]["fixtures"]["idaes-ebea0f54"]["nonsx"]["1.0"],
    "carbonation-return": REF["results"]["0.2.2"]["fixtures"]["idaes-ebea0f54"]["carbonation_return_live"],
}


def d1_inputs(case: str) -> tuple[dict[str, float], dict[str, float]]:
    """Concentrate in mol/h and the surrogate's asserted outputs (product, soda, gross mother), mol/h."""
    record = D1_CASES[case]
    inputs, out = record["inputs"], record["outputs"]
    if case.startswith("nonsx"):
        concentrate = dict(inputs["liquor_after_neutralization_mol_h"], C=0.0)
        concentrate["H2O"] = inputs["concentrate_water_kg_h"] / PROMMIS_WATER_KG_MOL
        product, soda = out["product_crystals_li2co3_mol_h"], out["soda_na2co3_mol_h"]
    else:
        concentrate = {e: n * inputs["raw_l_h"] for e, n in inputs["concentrate_mol_per_raw_l"].items()}
        product, soda = out["product_li2co3_mol_h"], out["na2co3_demand_mol_h"]
    expected = {"product": product, "soda": soda} | {f"mother {e}": n for e, n in out["gross_mother_mol_h"].items()}
    return concentrate, expected


def carbonation_loop(kind: str, concentrate_mol_h: dict[str, float], water_kg_mol: float) -> tuple[Any, dict[str, Any]]:
    """PrOMMiS a2d8904 strip_and_carbonation.connect on the conserved backend, solved square.

    Concentrate, soda ash and 90 % recycled mother liquor mix into the reactor; soda ash holds
    0.5 mol/kg excess carbonate (C - Li/2) in the mother liquor, on ``water_kg_mol`` kg per mol
    of water. No electroneutrality constraint is written anywhere.
    """
    m = flowsheet()
    fs = m.fs
    package = fs.params
    if kind == "precipitator":
        precipitator(fs, fs.params)
        package = fs.liquor
        inlet, liquid = fs.reactor.aqueous_inlet, fs.reactor.aqueous_outlet
        product = fs.reactor.precipitate_state_block[0].flow_mol_comp["Li2CO3"]
    else:
        fs.reactor = phase_flash(kind, fs.params, OUTLETS, isothermal=True)
        inlet, liquid = fs.reactor.inlet, fs.reactor.liq_outlet
        product = fs.reactor.sol_outlet.flow_mol_comp[0, "C"]
    fs.mixer = Mixer(
        property_package=package,
        inlet_list=["concentrate", "soda_ash", "recycle"],
        energy_mixing_type=MixingType.none,
        momentum_mixing_type=MomentumMixingType.none,
    )
    fs.splitter = Separator(
        property_package=package,
        outlet_list=["purge", "recycle"],
        split_basis=SplittingType.totalFlow,
        energy_split_basis=EnergySplittingType.none,
        momentum_balance_type=MomentumBalanceType.none,
    )
    fs.feed = Arc(source=fs.mixer.outlet, destination=inlet)
    fs.mother_liquor = Arc(source=liquid, destination=fs.splitter.inlet)
    fs.recycle = Arc(source=fs.splitter.recycle, destination=fs.mixer.recycle)
    pe.TransformationFactory("network.expand_arcs").apply_to(m)
    recycle = 0.9
    fs.splitter.split_fraction[0, "recycle"].fix(recycle)
    conc = {e: n / 3600 for e, n in concentrate_mol_h.items()}
    for e, n in conc.items():
        fs.mixer.concentrate_state[0].flow_mol_comp[e].fix(n)
    soda = fs.mixer.soda_ash_state[0].flow_mol_comp
    for e in ("H2O", "Li", "Cl"):
        soda[e].fix(0.0)
    fs.soda_ash = pe.Constraint(expr=soda["Na"] == 2 * soda["C"])
    mother = fs.splitter.mixed_state[0].flow_mol_comp
    fs.excess_carbonate = pe.Constraint(expr=mother["C"] - mother["Li"] / 2 == 0.5 * water_kg_mol * mother["H2O"])

    # PrOMMiS strip_and_carbonation.initialize: the closed-form steady state of the loop.
    water = conc["H2O"] * water_kg_mol
    s = 0.65 - reference_solid_mol_kg(conc["Cl"] / water)
    purge = {"H2O": conc["H2O"], "Cl": conc["Cl"], "Li": 2 * s * water, "C": (0.5 + s) * water}
    crystals = (conc["Li"] - purge["Li"]) / 2
    carbonate = crystals + purge["C"] - conc["C"]
    purge["Na"] = conc["Na"] + 2 * carbonate
    mixed_mother = {e: n / (1 - recycle) for e, n in purge.items()}
    soda_ash = {"H2O": 0.0, "Li": 0.0, "Na": 2 * carbonate, "Cl": 0.0, "C": carbonate}
    feed = {e: conc[e] + soda_ash[e] + recycle * mixed_mother[e] for e in LIQUOR}
    for block, amounts in (
        (fs.mixer.soda_ash_state, soda_ash),
        (fs.mixer.mixed_state, feed),
        (fs.splitter.mixed_state, mixed_mother),
        (fs.mixer.recycle_state, {e: recycle * n for e, n in mixed_mother.items()}),
        (fs.splitter.recycle_state, {e: recycle * n for e, n in mixed_mother.items()}),
        (fs.splitter.purge_state, purge),
    ):
        for e, n in amounts.items():
            block[0].flow_mol_comp[e].set_value(n)
    fs.splitter.split_fraction[0, "purge"].set_value(1 - recycle)
    if kind == "precipitator":
        seed_precipitator(fs, feed)
    else:
        for block in (fs.reactor.control_volume.properties_in, fs.reactor.control_volume.properties_out):
            for e, n in feed.items():
                block[0].flow_mol_comp[e].set_value(n)
            block.initialize()
    assert degrees_of_freedom(m) == 0
    scale_flows(m)
    solve(m)
    results = {
        "product": pe.value(product) * 3600,
        "soda": pe.value(soda["C"]) * 3600,
    } | {f"mother {e}": pe.value(fs.splitter.purge_state[0].flow_mol_comp[e]) * 3600 for e in LIQUOR}
    ports = [fs.mixer.outlet, liquid, fs.splitter.purge, fs.splitter.recycle]
    return m, {"results": results, "ports": ports, "feed": sum(feed.values())}


@pytest.mark.parametrize("kind", REACTOR_KINDS)
@pytest.mark.parametrize("case", list(D1_CASES))
def test_d1_gate_against_the_surrogate(kind: str, case: str) -> None:
    concentrate, surrogate = d1_inputs(case)
    # With the Engine's water molar mass on both sides, the conserved backend reproduces the
    # surrogate. The surrogate maps x kg of PrOMMiS water (0.018016 kg/mol) to x/M_engine Engine
    # water, so on that common basis every gate quantity matches.
    engine_basis = dict(concentrate, H2O=concentrate["H2O"] * PROMMIS_WATER_KG_MOL / water_kg_mol())
    m, matched = carbonation_loop(kind, engine_basis, water_kg_mol())
    atol = ATOL_PER_FEED * matched["feed"] * 3600
    for key, expected in surrogate.items():
        if key == "mother H2O":
            expected *= PROMMIS_WATER_KG_MOL / water_kg_mol()
        within(matched["results"][key], expected, atol, key)
    # Na = Cl + 2C - Li on every stream, without an electroneutrality constraint.
    for port in matched["ports"]:
        n = {e: pe.value(port.flow_mol_comp[0, e]) for e in LIQUOR}
        within(n["Na"], n["Cl"] + 2 * n["C"] - n["Li"], ATOL_PER_FEED * matched["feed"], port.name)
    check_saturation_branch(m)
    # On PrOMMiS's own water basis, the water-independent quantities still match the fixture,
    # and product, mother Li and C move by the 3.9e-5 water-basis difference of the surrogate.
    _, prommis = carbonation_loop(kind, concentrate, PROMMIS_WATER_KG_MOL)
    for key, expected in surrogate.items():
        difference = abs(prommis["results"][key] / expected - 1)
        if key in ("product", "mother Li", "mother C"):
            assert difference < 1e-4, key
        else:
            assert difference <= RTOL + atol / expected, key
