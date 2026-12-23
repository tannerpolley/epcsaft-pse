"""P10 isothermal VL removal. The bicarbonate case is outside its source domain."""

import subprocess
import sys
from dataclasses import replace
from functools import cache
from math import fsum, inf, log
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pyomo.environ as p  # type: ignore[import-untyped]
import pytest
from epcsaft import equilibrium as eq
from epcsaft.examples.li_bicarbonate.model import CL, GAS, LI, NA, B, C, K, W
from idaes.core import FlowDirection, FlowsheetBlock, MaterialFlowBasis  # type: ignore[import-untyped]
from idaes.core.util import scaling as iscale  # type: ignore[import-untyped]
from idaes.models.unit_models import MSContactor  # type: ignore[import-untyped]
from pyomo.opt import SolverResults  # type: ignore[import-untyped]
from test_conserved_properties import vlse
from test_mscontactor_flows import (
    FluidStreamParameters,
    _assert_amount_parity,
    _assert_square_full_rank,
    _mol_flow,
    _solve_coupled,
    consistent_mea_masses,
)

from epcsaft_pse import (
    EpcsaftBlock,
    SaturationBranchError,
    adapt_mscontactor,
    check_solid_branches,
    get_coupled_cyipopt_solver,
    mscontactor_reactions,
)
from epcsaft_pse._contactor.streams import fluid_phases

T, P = 293.15, 5e5
PHASES = {"L": "Liq", "V": "Vap"}
STREAMS = {"liquid": "L", "gas": "V"}


def _feed(li: float) -> dict[str, float]:
    return {W: 55.508373438188656, LI: li, C: li / 2, GAS: 5 - li / 2, NA: 0.025, K: 0.0002, CL: 0.0252}


def _case(
    li: float, *, mass: bool = False, package: bool = False, reverse: bool = False, cascade: bool = False
) -> tuple[Any, dict[str, Any]]:
    options = vlse(T, P)
    model, problem = options["model"], options["problem"]
    if reverse:
        problem = replace(problem, phases=problem.phases[::-1])
    basis = MaterialFlowBasis.mass if mass else MaterialFlowBasis.molar
    mw = dict(zip(model.component_ids, model.parameters.molar_masses, strict=True))
    mw.update({j: v for j, v in consistent_mea_masses().items() if j in mw})
    m = p.ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    streams = {}
    for name, phase in STREAMS.items():
        liquid = name == "liquid"
        params = FluidStreamParameters(
            phase=PHASES[phase], phase_kind="liquid" if liquid else "vapor",
            components=model.component_ids if liquid else (W, GAS), flow_basis=basis,
        )
        m.fs.add_component(name + "_params", params)
        streams[name] = {
            "property_package": params, "has_energy_balance": False, "has_pressure_balance": liquid,
            "flow_direction": FlowDirection.forward if liquid else FlowDirection.backward,
            "side_streams": [2] if cascade and liquid else None,
        }
    reactions = None
    if package:
        kwargs = {"model": model, "phases": PHASES, "flow_basis": basis, "molar_masses": mw if mass else None}
        reactions = mscontactor_reactions(problem, **kwargs)
        assert reactions == mscontactor_reactions(replace(problem, solids=[]), **kwargs)
    m.fs.unit = unit = MSContactor(
        number_of_finite_elements=2 if cascade else 1, streams=streams, heterogeneous_reactions=reactions
    )
    feed = _feed(li)
    for name in STREAMS:
        inlet = getattr(unit, name + "_inlet_state")[0]
        inlet.temperature.fix(T)
        inlet.pressure.fix(P)
        for j in inlet.component_list:
            n = feed.get(j, 0.0) if (name == "gas") == (j == GAS) else 0.0
            inlet.flow[j].fix(n * (mw[j] if mass else 1.0))
    if cascade:
        side = unit.liquid_side_stream_state[0, 2]
        side.temperature.fix(T)
        for j in side.component_list:
            side.flow[j].fix({LI: 1, C: 0.5}.get(j, 0.0))
        unit.gas[0, 2].flow[W].set_value(0.01)
        unit.gas[0, 2].flow[GAS].set_value(feed[GAS])
    return m, {
        "model": model, "problem": problem, "temperature": T, "counter_ion": CL, "identity_component": GAS if reverse else W,
        "engine_phases": STREAMS, "molar_masses": mw if mass else None,
    }


def _closure(m: Any, cfg: dict[str, Any], li: float, *, side_li: float = 0) -> None:
    unit = m.fs.unit
    mw = cfg["molar_masses"]
    model = cfg["model"]
    feed = _feed(li)
    n = {j: 0.0 for j in model.component_ids}
    for st in (unit.liquid[0, unit.elements.last()], unit.gas[0, 1]):
        for j in st.component_list:
            n[j] += _mol_flow(st, j, unit.flow_basis, mw)
    solid = sum(p.value(stage.solid_removal) for stage in unit.equilibrium_stages.values())
    li_in = li + side_li
    assert abs(li_in - n[LI] - 2 * solid) <= 1e-10 * li_in
    assert abs(5 + side_li / 2 - n[C] - n[GAS] - n[B] - solid) <= 1e-10 * (5 + side_li / 2)
    for j in (NA, K, CL):
        assert abs(feed[j] - n[j]) <= 1e-10 * feed[j]
    charges = [z * n[j] for j, z in zip(model.component_ids, model.parameters.charge_numbers, strict=True)]
    assert abs(fsum(charges)) <= 1e-10 * fsum(map(abs, charges))
    if li_in == 4:
        # Omitting or doubling the sink must give opposite, macroscopic Li residuals.
        assert li_in - n[LI] == pytest.approx(1.968, abs=0.0005)
        assert li_in - n[LI] - 4 * solid == pytest.approx(-1.968, abs=0.0005)


# Release 0.2.2 refuses every declared solid before searching. Later builds of the same version search.
SOLID_REFUSAL = "stability trials are not admitted with solids"


def _native_stability(model: Any, problem: Any) -> Any:
    """Ask the Engine directly. Return its report, or None for the release refusal alone."""
    native = eq.solve_equilibrium(model, problem)
    assert native.success, native.message
    assert native.solid_amounts[0] > 0
    compiled = eq.compile_problem(model, problem)
    try:
        return eq.stability_test(compiled, native)
    except ValueError as error:
        # An Engine with the later search interface has no reason to refuse a solid.
        if str(error) != SOLID_REFUSAL or hasattr(eq, "stability_test_global"):
            raise
        return None


@cache
def _unstable_solid_case() -> tuple[Any, Any, Any]:
    """Omit the vapor from a CO2-rich liquid with Li2CO3, so a working search must find it."""
    options = vlse(T, P)
    model, problem = options["model"], options["problem"]
    liquid = [phase for phase in problem.phases if phase.kind == "liquid"]
    problem = replace(problem, phases=liquid, feed=eq.Amounts(_feed(4)))
    report = _native_stability(model, problem)
    if report is not None:
        assert report.descent == "resolved_descent", report.message
        assert any(t.phase.kind.name == "Vapor" and t.quantities["tpd_over_rt"] < 0 for t in report.witnesses)
    return model, problem, report


def _assert_solid_stability(audit: dict[str, Any], cfg: dict[str, Any], li: float) -> None:
    report = _native_stability(cfg["model"], replace(cfg["problem"], feed=eq.Amounts(_feed(li))))
    # One Engine cannot search the unstable state and refuse this one, or the reverse.
    assert (report is None) == (_unstable_solid_case()[2] is None)
    if report is None:
        assert audit["stability"] == {"status": "refused", "message": SOLID_REFUSAL}
        return
    # A finite search that finished every trial. It does not prove global stability.
    assert report.completed and report.trials and not report.undecided and not report.witnesses, report.message
    assert report.descent == "no_witness"
    assert audit["stability"] == {"status": "none found (not a certificate)", "message": report.message}


def test_unstable_fluid_with_solid_reaches_audit() -> None:
    model, problem, report = _unstable_solid_case()
    feed = _feed(4)
    m = p.ConcreteModel()
    m.b = EpcsaftBlock(
        model=model, problem=problem, mode="equilibrium", state={"temperature": T, "pressure": P},
        composition={j: feed.get(j, 0.0) for j in model.component_ids}, basis="mol", counter_ion=CL,
        outputs={("solid_amount", problem.solids[0].name): None},
    )
    m.b.initialize()
    audit = m.b.audit()
    assert audit["cold"]["status"] == "same", audit
    if report is None:
        assert audit["stability"] == {"status": "refused", "message": SOLID_REFUSAL}
    else:
        assert audit["stability"] == {"status": "witness found", "message": report.message}


@pytest.mark.parametrize("li", [0, 1, 2, 2.03, 2.032214438463, 2.032214445292, 2.035, 4, 4.6, 5, 6])
def test_solid_branch(li: float) -> None:
    m, cfg = _case(li, reverse=li == 4.6)
    unit = m.fs.unit
    model = cfg["model"]
    problem = replace(cfg["problem"], feed=eq.Amounts(_feed(li)))
    if li in (5, 6):
        trial = eq.solve_equilibrium(model, replace(problem, solids=[]))
        assert not trial.success and trial.topology_event == eq.TopologyEvent.PhaseDisappeared
    adapter = adapt_mscontactor(unit, **cfg)
    stage = adapter.stages[0, 1]
    present = li >= 2.032214445292
    if present:
        stage.solid_removal.set_value(0.98 * stage.solid_removal.value)
    else:
        assert stage.solid_removal.fixed
        assert all("solid_amount" not in str(c.body) for c in m.component_data_objects(p.Constraint, active=True))
    _solve_coupled(m)
    _assert_square_full_rank(m)
    _closure(m, cfg, li)
    audit = adapter.audit()[0, 1]
    report = audit["solid"]
    assert report["status"] == "passed", report
    assert report["branch"] == ("present" if present else "absent")
    if present:
        assert report["removal"] > 0 and abs(report["index"]) <= 1e-8 and report["replay"] == "same"
        _assert_solid_stability(audit, cfg, li)
    else:
        assert report["removal"] == 0.0 and report["index"] <= 1e-8
        if li == 0:
            assert report["index"] == -inf
    if li in (2.032214438463, 2.032214445292):
        # Pinned zero is an independent Engine oracle for the suppressed liquid's ln index.
        pinned = replace(problem.solids[0], amount=eq.Pinned(0))
        trial = eq.solve_equilibrium(model, replace(problem, solids=[pinned]))
        assert trial.success, trial.message
        index = log(10) * trial.solid_affinity_decades[0]
        assert index == pytest.approx(2e-8 if present else 5e-9, abs=1e-10)
        if not present:
            assert report["index"] == pytest.approx(index, abs=1e-10)
    _parity(m, cfg, _feed(li))


def _parity(m: Any, cfg: dict[str, Any], feed: dict[str, float]) -> None:
    model, unit = cfg["model"], m.fs.unit
    li = feed[LI]
    problem = replace(cfg["problem"], feed=eq.Amounts(feed))
    # With zero Li the Engine removes its phase support and refuses a declared Li2CO3.
    result = eq.solve_equilibrium(model, problem if li else replace(problem, solids=[]))
    assert result.success, result.message
    total = sum(feed.values())
    _assert_amount_parity(unit.equilibrium_stages[0, 1].solid_removal.value, result.solid_amounts[0] if li else 0.0, total)
    for i, phase in enumerate(problem.phases):
        st = getattr(unit, "liquid" if phase.kind == "liquid" else "gas")[0, 1]
        for j in st.component_list:
            actual = _mol_flow(st, j, unit.flow_basis, cfg["molar_masses"])
            expected = result.amounts[i] * result.phase_mole_fractions(i)[model.component_ids.index(j)]
            _assert_amount_parity(actual, expected, total)


@pytest.mark.parametrize("li", [1, 2, 4])
def test_zero_spectators_preserve_solid_branch(li: float) -> None:
    m, cfg = _case(li)
    unit = m.fs.unit
    spectators = {K: 0.0, CL: 0.025} if li < 4 else {K: 0.0, NA: 0.0, CL: 0.0}
    feed = _feed(li) | spectators
    for j, n in spectators.items():
        unit.liquid_inlet_state[0].flow[j].fix(n)
    adapter = adapt_mscontactor(unit, **cfg, charge_tolerance=1e-10)
    _solve_coupled(m)
    _assert_square_full_rank(m)
    _parity(m, cfg, feed)
    report = adapter.audit()[0, 1]["solid"]
    assert report["status"] == "passed", report
    outlet = unit.liquid[0, 1].flow
    assert all(outlet[j].value == 0 for j, n in spectators.items() if n == 0)
    if li == 4:
        assert report["removal"] > 0 and report["replay"] == "same"
        return

    problem = cfg["problem"]
    pinned = replace(problem.solids[0], amount=eq.Pinned(0))
    trial = eq.solve_equilibrium(cfg["model"], replace(problem, feed=eq.Amounts(feed), solids=[pinned]))
    assert trial.success, trial.message
    assert report["removal"] == 0
    assert report["index"] == pytest.approx(log(10) * trial.solid_affinity_decades[0], abs=1e-10)
    if li == 1:
        outlet[CL].set_value(feed[CL] + 1e-8)
        with pytest.raises(SaturationBranchError, match="Charge imbalance"):
            check_solid_branches(m)
    else:
        outlet[LI].set_value(0)  # zero activity cannot excuse a negative eliminated chloride
        with pytest.raises(SaturationBranchError, match="Negative eliminated weight"):
            check_solid_branches(m)


def test_countercurrent_with_liquid_side_feed() -> None:
    m, cfg = _case(4, cascade=True)
    adapter = adapt_mscontactor(m.fs.unit, **cfg)
    _solve_coupled(m)
    _assert_square_full_rank(m)
    _closure(m, cfg, 4, side_li=1)
    for audit in adapter.audit().values():
        assert audit["solid"]["status"] == "passed", audit


@pytest.mark.parametrize("mass,package", [(False, True), (True, False), (True, True)])
def test_scaled_formula_balance_and_construction_package(mass: bool, package: bool) -> None:
    m, cfg = _case(4, mass=mass, package=package)
    unit = m.fs.unit
    iscale.constraint_scaling_transform(unit.liquid_material_balance[0, 1, LI], 7.0)
    adapter = adapt_mscontactor(unit, **cfg)
    _solve_coupled(m)
    _assert_square_full_rank(m)
    _closure(m, cfg, 4)
    _parity(m, cfg, _feed(4))
    assert adapter.audit()[0, 1]["solid"]["replay"] == "same"


def _snapshot(unit: Any) -> Any:
    return (
        [(c.name, id(c.expr)) for c in unit.component_data_objects(p.Constraint)],
        [(v.name, v.value, v.fixed, v.stale, iscale.get_scaling_factor(v)) for v in unit.component_data_objects(p.Var)],
        tuple(unit.component_map()),
    )


def test_admission_before_native_or_mutation(monkeypatch: pytest.MonkeyPatch) -> None:
    m, cfg = _case(1)
    mass_m, mass_cfg = _case(4, mass=True)
    unit, problem = m.fs.unit, cfg["problem"]
    solid = problem.solids[0]
    liquid, vapor = problem.phases
    before = _snapshot(unit)
    monkeypatch.setattr(eq, "solve_equilibrium", lambda *args: pytest.fail("premature native solve"))
    with pytest.raises(ValueError, match="without solids"):
        fluid_phases(problem)
    with pytest.raises(ValueError, match="energy=True"):
        adapt_mscontactor(unit, **cfg, energy=True)
    invalid_cases: list[tuple[dict[str, Any], str]] = [
        ({"solids": [solid, solid]}, "one solid"),
        ({"solids": [replace(solid, amount=eq.Pinned(0))]}, "Pinned"),
        ({"phases": [liquid, replace(vapor, kind="liquid")]}, "two liquids"),
        ({"solids": [replace(solid, correlation=None, equilibrium_constant=1)]}, "ln K"),
        ({"neutral_reference": None}, "neutral_reference"),
        ({"phases": [replace(liquid, support=[j for j in liquid.support if j != LI]), vapor]}, LI),
    ]
    for change, reason in invalid_cases:
        invalid = replace(problem, **change)
        with pytest.raises(ValueError, match=reason):
            mscontactor_reactions(invalid)
        with pytest.raises(ValueError, match=reason):
            adapt_mscontactor(unit, **(cfg | {"problem": invalid}))
    assert _snapshot(unit) == before
    with pytest.raises(ValueError, match="does not conserve mass"):
        adapt_mscontactor(mass_m.fs.unit, **(mass_cfg | {"molar_masses": None}))
    inlet = unit.liquid_inlet_state[0]
    inlet.flow[B].unfix()
    with pytest.raises(ValueError, match="G1"):
        adapt_mscontactor(unit, **cfg)
    inlet.flow[B].fix(0)
    inlet.flow[CL].fix(_feed(1)[CL] + 1e-8)
    with pytest.raises(ValueError, match="Charge imbalance"):
        adapt_mscontactor(unit, **cfg, charge_tolerance=1e-10)
    inlet.flow[C].fix(1)
    with pytest.raises(ValueError, match="Negative eliminated weight"):
        adapt_mscontactor(unit, **cfg)


def test_solid_formula_admission(monkeypatch: pytest.MonkeyPatch) -> None:
    m, cfg = _case(1)
    unit, problem = m.fs.unit, cfg["problem"]
    before = _snapshot(unit)
    monkeypatch.setattr(eq, "solve_equilibrium", lambda *args: pytest.fail("premature native solve"))
    for formula in ({LI: -2, C: -1}, {}, {LI: 0}, {LI: inf}, {LI: float("nan")}):
        invalid = replace(problem, solids=[replace(problem.solids[0], formula=formula)])
        with pytest.raises(ValueError, match="formula"):
            mscontactor_reactions(invalid)
        with pytest.raises(ValueError, match="formula"):
            adapt_mscontactor(unit, **(cfg | {"problem": invalid}))
    assert _snapshot(unit) == before

    _move(unit, 0)
    before = _snapshot(unit)
    charged = replace(problem, solids=[replace(problem.solids[0], formula={LI: 1, C: 1})])
    assert mscontactor_reactions(problem) == mscontactor_reactions(replace(problem, solids=[]))
    with pytest.raises(ValueError, match="charge neutral"):
        mscontactor_reactions(charged, model=cfg["model"])
    with pytest.raises(ValueError, match="charge neutral"):
        adapt_mscontactor(unit, **(cfg | {"problem": charged}))
    assert _snapshot(unit) == before


def test_refusals_preserve_both_native_messages_and_unit(monkeypatch: pytest.MonkeyPatch) -> None:
    m, cfg = _case(7)
    unit = m.fs.unit
    unit.gas[0, 1].flow[GAS].stale = True
    before = _snapshot(unit)
    with pytest.raises(ValueError, match=r"Solid-free: phase V vanished.*Free solid: phase V vanished"):
        adapt_mscontactor(unit, **cfg)
    assert _snapshot(unit) == before

    def fail(model: Any, problem: eq.Problem) -> Any:
        assert not problem.solids, "unexpected Free solve"
        return SimpleNamespace(success=False, topology_event=eq.TopologyEvent.BranchEnd, message="injected failure")

    monkeypatch.setattr(eq, "solve_equilibrium", fail)
    with pytest.raises(ValueError, match="injected failure"):
        adapt_mscontactor(unit, **cfg)
    assert _snapshot(unit) == before



@pytest.mark.parametrize("li", [7, 1, 4])
def test_refused_attachment_keeps_loaded_flowsheet_solution(li: float) -> None:
    m, cfg = _case(li, cascade=li != 7)
    if li != 7:
        # Fail stage two after initializing an absent or occupied solid on stage one.
        m.fs.unit.liquid_side_stream_state[0, 2].flow[LI].fix(1.1)
    m.upstream = p.Var()
    outlet = m.fs.unit.liquid[0, 1]
    initial = SolverResults()
    solution = initial.solution.add()
    solution._cuid = False
    for var, val in ((outlet.temperature, T), (outlet.pressure, P), (m.upstream, 1.5)):
        solution.variable[var.name] = {"Value": val}
    m.solutions.load_from(initial)

    def current_values() -> dict[str, float]:
        saved = SolverResults()
        m.solutions.store_to(saved, skip_stale_vars=True)
        return {k: v["Value"] for k, v in saved.solution[0].variable.items()}

    before = current_values()
    with pytest.raises(ValueError, match="phase V vanished" if li == 7 else "Charge imbalance"):
        adapt_mscontactor(m.fs.unit, **cfg)
    assert current_values() == before
    outlet.temperature.set_value(T + 1)
    assert current_values() == {outlet.temperature.name: T + 1}


def test_later_selection_failure_rolls_back_earlier_stage(monkeypatch: pytest.MonkeyPatch) -> None:
    m, cfg = _case(4, cascade=True)
    unit = m.fs.unit
    before = _snapshot(unit)
    native = eq.solve_equilibrium

    def refuse_second(model: Any, problem: Any) -> Any:
        if problem.feed.values[B] > 0:  # equilibrated liquid entering the second stage
            return SimpleNamespace(success=False, topology_event=eq.TopologyEvent.BranchEnd, message="stage two")
        return native(model, problem)

    monkeypatch.setattr(eq, "solve_equilibrium", refuse_second)
    with pytest.raises(ValueError, match="stage two"):
        adapt_mscontactor(unit, **cfg)
    assert _snapshot(unit) == before


def _move(unit: Any, li: float) -> None:
    feed = _feed(li)
    for j in (LI, C):
        unit.liquid_inlet_state[0].flow[j].fix(feed[j])
    unit.gas_inlet_state[0].flow[GAS].fix(feed[GAS])


def test_moved_feeds_and_read_only_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    m, cfg = _case(1)
    unit = m.fs.unit
    adapt_mscontactor(unit, **cfg)
    _move(unit, 4)
    native = eq.solve_equilibrium

    def no_suppressed(model: Any, problem: eq.Problem) -> Any:
        assert problem.solids, "post-solve check repeated the solid-free solve"
        return native(model, problem)

    monkeypatch.setattr(eq, "solve_equilibrium", no_suppressed)
    solver = get_coupled_cyipopt_solver(m, tol=1e-12, constr_viol_tol=1e-12)
    unit.gas[0, 1].flow[GAS].stale = True
    before = _snapshot(unit)
    with pytest.raises(SaturationBranchError, match=r"index 3\.2486"):
        solver.solve(m, return_nlp=True, load_solutions=False)
    assert _snapshot(unit) == before
    with pytest.raises(SaturationBranchError, match=r"index 3\.2486"):
        solver.solve(m)
    monkeypatch.setattr(eq, "solve_equilibrium", native)
    m, cfg = _case(4)
    unit = m.fs.unit
    adapter = adapt_mscontactor(unit, **cfg)
    _solve_coupled(m)
    _move(unit, 6)
    unit.gas[0, 1].flow[GAS].set_value(1.2)
    before = _snapshot(unit)
    result, _ = get_coupled_cyipopt_solver(m).solve(m, return_nlp=True, load_solutions=False)
    assert result.solver.termination_condition == p.TerminationCondition.optimal
    assert _snapshot(unit) == before
    monkeypatch.setattr(eq, "solve_equilibrium", no_suppressed)
    _solve_coupled(m)
    _parity(m, cfg, _feed(6))
    stage = adapter.stages[0, 1]
    assert stage.solid_removal.value == pytest.approx(1.98372789, rel=1e-8)
    unit.gas[0, 1].flow[GAS].set_value(0.1)
    before = _snapshot(unit)
    with pytest.raises(SaturationBranchError, match="differs from native replay"):
        check_solid_branches(m)
    assert adapter.audit()[0, 1]["solid"]["status"] == "failed"
    assert _snapshot(unit) == before


def test_nonoptimal_termination_keeps_solver_status() -> None:
    m, cfg = _case(4)
    stage = adapt_mscontactor(m.fs.unit, **cfg).stages[0, 1]
    stage.solid_removal.set_value(0.1)
    result, _ = get_coupled_cyipopt_solver(m, max_iter=0).solve(m, return_nlp=True)
    assert result.solver.termination_condition == p.TerminationCondition.maxIterations
    with pytest.raises(SaturationBranchError, match="solid_amount"):
        check_solid_branches(m)


@pytest.mark.parametrize("start,end", [(4, 1), (1, 5), (6, 7)])
def test_incompatible_move_is_never_accepted(start: int, end: int) -> None:
    # ASL can exit the Python process while evaluating a refused NL row.
    run = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), str(start), str(end)],
        text=True, capture_output=True, check=False,
    )
    log = run.stdout + run.stderr
    assert "solving moved feed" in log, log[-2000:]
    if run.returncode == 0:
        assert "branch refused" in log, log[-2000:]
    else:
        reason = "solid Li2CO3 is absent" if end == 1 else "phase V vanished"
        assert run.returncode == 1 and reason in log, log[-2000:]


if __name__ == "__main__":
    m, cfg = _case(float(sys.argv[1]))
    adapt_mscontactor(m.fs.unit, **cfg)
    _move(m.fs.unit, float(sys.argv[2]))
    print("solving moved feed", flush=True)
    try:
        _solve_coupled(m)
    except SaturationBranchError:
        print("branch refused")
