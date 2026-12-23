"""Vapor–liquid stages with free pure solids removed at the liquid port."""

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from math import fsum, inf, isfinite
from typing import Any

from epcsaft import Mixture
from epcsaft import equilibrium as eq
from idaes.core.util import scaling as iscale  # type: ignore[import-untyped]
from pyomo.core.expr.visitor import identify_variables  # type: ignore[import-untyped]
from pyomo.environ import Block, Var, is_constant, value  # type: ignore[import-untyped]
from pyomo.environ import units as u

from .._capabilities import supports_phase_enthalpy
from ..block import EpcsaftBlock, EpcsaftBlockData
from ..composition import magnitude
from ..equilibrium import AMOUNT_RTOL, admits_trace, candidate_audit, require_candidates
from ..properties import SATURATION_THRESHOLD, SaturationBranchError
from .energy import _G1
from .flows import MOLAR_FLOW, MOLAR_MASS, to_molar_flow
from .streams import fluid_phases


def admit_solid(
    problem: eq.Problem, *, model: Mixture | None, energy: bool = False, candidate_solids: bool = False
) -> eq.Problem:
    """Keep the solid out of fluid admission, reactions and transfer row selection."""
    if candidate_solids:
        require_candidates(problem)
    if not problem.solids:
        return problem
    if energy and (not supports_phase_enthalpy() or any(not s.calorics for s in problem.solids)):
        raise ValueError("Solid removal with energy=True needs qualified solid calorics and Engine v10 phase_enthalpy")
    if not candidate_solids and len(problem.solids) != 1:
        raise ValueError("Solid removal requires exactly one solid")
    fluid = replace(problem, solids=[])
    phases = fluid_phases(fluid)
    if {p.kind for p in phases} != {"liquid", "vapor"}:
        raise ValueError("Solid removal requires one liquid and one vapor; two liquids are not qualified")
    liquid = next(p for p in phases if p.kind == "liquid")
    for solid in problem.solids:
        if not isinstance(solid.amount, eq.Free):
            raise ValueError("Solid removal requires a Free solid, not a Pinned amount")  # noqa: TRY004 - valid Engine specification
        if solid.correlation is None or solid.equilibrium_constant is not None or problem.neutral_reference is None:
            raise ValueError("Solid removal requires a ln K(T) law and neutral_reference")
        for j, nu in solid.formula.items():
            if not isfinite(nu) or nu < 0:
                raise ValueError(f"Solid formula coefficient for {j} must be finite and nonnegative")
            if nu and j not in (liquid.support or ()):
                raise ValueError(f"Solid formula species {j} is outside the liquid support")
        if not any(solid.formula.values()):
            raise ValueError("Solid formula requires at least one positive coefficient")
        if model is not None:
            charges = dict(zip(model.component_ids, model.parameters.charge_numbers, strict=True))
            if fsum(nu * charges[j] for j, nu in solid.formula.items() if nu) != 0:
                raise ValueError("Solid formula must be charge neutral")
    return fluid


SolidInlets = Mapping[tuple[Any, Any, str], Mapping[str, Any]]


def solid_inlets(
    unit: Any, model: Mixture, problem: eq.Problem, specs: SolidInlets | None, energy: bool,
) -> dict[tuple[Any, Any], dict[str, tuple[Any, Any]]]:
    """Validate before attachment. A pure solid's native H/n depends only on T and P."""
    result: dict[tuple[Any, Any], dict[str, tuple[Any, Any]]] = {}
    indices = {solid.name: i for i, solid in enumerate(problem.solids)}
    if specs is not None and not isinstance(specs, Mapping):
        raise ValueError("Incoming solids must map (time, element, solid name) to specifications")
    for key, spec in (specs or {}).items():
        if not isinstance(key, tuple) or len(key) != 3:
            raise ValueError("Incoming solid keys must be (time, element, solid name)")
        t, e, name = key
        if t not in unit.flowsheet().time or e not in unit.elements or name not in indices:
            raise ValueError(f"Unknown incoming solid or stage: {(t, e, name)}")
        if not isinstance(spec, Mapping) or "flow" not in spec:
            raise ValueError("Each incoming solid needs a flow")
        flow = magnitude(spec["flow"], MOLAR_FLOW) * MOLAR_FLOW
        if not isfinite(value(flow)) or value(flow) < 0:
            raise ValueError("Incoming solid flow must be finite and nonnegative")
        keys = set(spec)
        if keys == {"flow"} and not energy:
            h = 0 * u.W
        elif energy and keys == {"flow", "enthalpy"}:
            h = magnitude(spec["enthalpy"], u.W) * u.W
        elif energy and keys in ({"flow", "temperature"}, {"flow", "temperature", "pressure"}):
            temp = magnitude(spec["temperature"], u.K)
            pressure = magnitude(spec.get("pressure", problem.P), u.Pa)
            if any(not is_constant(x) or not isfinite(value(x)) or value(x) <= 0 for x in (temp, pressure)):
                raise ValueError("Incoming solid temperature and pressure require positive finite numbers")
            reference = eq.solve_equilibrium(model, replace(problem, T=value(temp), P=value(pressure)))
            i = indices[name]
            if not reference.success or not reference.solid_amounts[i] > 0:
                raise ValueError(f"Incoming {name} must be present in the declared reference feed at T, P "
                                 f"to derive molar enthalpy. Supply enthalpy directly. {reference.message}")
            read = eq.derivative(model, reference, ("SolidEnthalpy", i), "temperature_k")
            if read.value is None:
                raise ValueError(str(read.diagnostic_message))
            h = flow * (read.value / reference.solid_amounts[i]) * u.J / u.mol
        else:
            raise ValueError("Specify incoming solid flow, plus enthalpy or temperature only for energy=True")
        if not isfinite(value(h)):
            raise ValueError("Incoming solid enthalpy must be finite")
        result.setdefault((t, e), {})[name] = flow, h
    return result


@contextmanager
def preserve_initialization(unit: Any, enabled: bool) -> Iterator[None]:
    """An earlier stage may have seeded interstage flows before a later selection fails."""
    if not enabled:
        yield
        return
    saved = [(v, v.value, v.stale, iscale.get_scaling_factor(v)) for v in unit.component_data_objects(Var)]
    unscaled = [b for b in unit.block_data_objects() if b.component("scaling_factor") is None]
    # A write to a current variable invalidates a loaded solution across the flowsheet.
    for var, *_ in saved:
        var.stale = True
    try:
        yield
    except Exception:
        for var, initial, stale, scale in saved:
            var.stale = True
            var.set_value(initial, skip_validation=True)
            var.stale = stale
            if scale is None:
                iscale.unset_scaling_factor(var)
        for b in unscaled:
            if b.component("scaling_factor") is not None and not b.scaling_factor:
                b.del_component("scaling_factor")
        raise
    else:
        for var, _, stale, _ in saved:
            if not stale:
                var.stale = False


def _index(block: Any, liquid: Mapping[str, float]) -> float:
    """Check the declared liquid before evaluating its electroneutral property weights."""
    cfg = block.config
    solid = cfg.solids[0]
    if not all(isfinite(n) and n >= 0 for n in liquid.values()) or sum(liquid.values()) <= 0:
        raise ValueError("Expected nonnegative liquid amounts and a positive liquid total")
    # Close the ASL charge sum on its last populated ion so projection leaves absent ions at zero.
    comp = block._composition
    ion = next((cfg.species[j] for j in reversed(comp.keys) if comp.charges[j] and liquid[cfg.species[j]] > 0), None)
    probe = Block(concrete=True)
    probe.state = EpcsaftBlock(
        model=cfg.model,
        state={"temperature": value(block._state[0]), "pressure": value(block._state[1])},
        composition=liquid,
        basis="mol",
        counter_ion=ion,
        charge_tolerance=cfg.charge_tolerance,
        _allow_uneliminated_charge=ion is None,
        solids=cfg.solids,
        neutral_reference=cfg.problem.neutral_reference,
        outputs={},
    )
    probe.state._check_charge()
    if any(nu and liquid[j] == 0 for j, nu in solid.formula.items()):
        return -inf  # zero activity product, no logarithm or derivative at the boundary
    index = value(probe.state._property("saturation_index", solid.name))
    if not isfinite(index):
        raise ValueError(f"Nonfinite saturation index for {solid.name}")
    return index


def _native_index(block: Any, result: eq.EquilibriumResult) -> float:
    if not result.success or result.phase_count != 2 or not all(n > 0 for n in result.amounts):
        raise ValueError("Expected both declared fluids: " + result.message)
    phases = block.config.problem.phases
    i = next(i for i, phase in enumerate(phases) if phase.kind == "liquid")
    liquid = dict(zip(block.config.model.component_ids, result.phase_mole_fractions(i), strict=True))
    return _index(block, liquid)


def _occupied_index(block: Any, result: eq.EquilibriumResult) -> float:
    index = _native_index(block, result)
    if not result.solid_amounts[0] > 0 or abs(index) > SATURATION_THRESHOLD:
        raise ValueError(f"Expected positive solid at saturation, got {result.solid_amounts[0]:g} and index {index:g}")
    return index


def select_solid(block: Any) -> None:
    """Select the fixed branch before compiling the stage ASL record."""
    cfg, comp = block.config, block._composition
    complete = replace(cfg.problem, solids=cfg.solids)
    amounts = {}
    for j in comp.keys:
        weight = comp.weights[j]
        n = value(weight)
        if not isfinite(n) or n < 0:
            raise ValueError(f"Invalid stage feed for {j}: {n:g} mol/s")
        if (n == 0 and j != comp.counter_ion and any(True for _ in identify_variables(weight, include_fixed=False))
                and not admits_trace(complete, cfg.species[j])):
            raise ValueError(f"{j} is initialized at 0; {_G1}")
        amounts[cfg.species[j]] = n
    fluid = replace(cfg.problem, feed=eq.Amounts(amounts), T=value(block._state[0]), P=value(block._state[1]))
    if not sum(amounts.values()) > 0:
        raise ValueError("Solid removal requires positive total feed")
    stage = block.parent_block()
    if cfg.candidate_solids:
        cfg.problem = replace(fluid, solids=cfg.solids)
        stage._solid_anchor = eq.solve_equilibrium(cfg.model, cfg.problem)
        stage._solid_messages = stage._solid_anchor.message
        if not stage._solid_anchor.success:
            raise ValueError(stage._solid_messages)
        stage.solid_removal = Var([s.name for s in cfg.solids], units=MOLAR_FLOW, bounds=(0, None))
        for solid in cfg.solids:
            cfg.outputs["solid_amount", solid.name] = stage.solid_removal[solid.name]
        return
    trial = eq.solve_equilibrium(cfg.model, fluid)
    stage.solid_removal = Var(units=MOLAR_FLOW, bounds=(0, None))
    if trial.success:
        if _native_index(block, trial) <= SATURATION_THRESHOLD:
            stage.solid_removal.fix(0.0)
            if stage.component("system_enthalpy") is not None:
                # Keep the neutral salt reference even on the absent branch.
                cfg.problem = replace(fluid, solids=cfg.solids)
                cfg.candidate_solids = True  # ASL rejects Pinned(0). The scalar outlet stays fixed.
            return
    elif trial.topology_event != eq.TopologyEvent.PhaseDisappeared:
        raise ValueError("Solid-free equilibrium failed: " + trial.message)

    cfg.problem = replace(fluid, solids=cfg.solids)
    stage._solid_messages = "Solid-free: " + trial.message
    result = eq.solve_equilibrium(cfg.model, cfg.problem)
    stage._solid_messages += " Free solid: " + result.message
    _occupied_index(block, result)
    stage._solid_anchor = result
    cfg.outputs["solid_amount", cfg.solids[0].name] = stage.solid_removal


def _outlets(block: Any) -> dict[tuple[str, str], Any]:
    outlets = {pair: flow for pair, (flow, _) in block.conserved.items()}
    outlets.update({pair: flow for (name, pair), flow in block.outputs.items() if name == "phase_comp_amount"})
    return outlets


def _compare(block: Any, result: eq.EquilibriumResult, *, anchor: bool) -> None:
    rows = block._equilibrium
    total = sum(value(n) for n in block._composition.weights.values())
    outlets = _outlets(block)
    rtol = 1e-8 if anchor else AMOUNT_RTOL  # P7 initialization and cold-audit budgets, respectively
    for key, expected in rows._amounts(result).items():
        name, pair = key
        if name == "phase_comp_amount" and pair not in outlets:
            continue
        if anchor:
            actual = value(rows.row(key))
        elif name == "solid_amount":
            actual = value(block.outputs[key])
        else:
            actual = value(to_molar_flow(outlets[pair], pair[1], block.config.outlet_molar_masses))
        if not abs(actual - expected) <= rtol * abs(expected) + 1e-10 * total:
            raise ValueError(f"{key} differs from native replay: {actual:g} vs {expected:g} mol/s")


@contextmanager
def verify_anchor(stage: Any) -> Iterator[None]:
    try:
        yield
        if hasattr(stage, "_solid_anchor"):
            _compare(stage.equilibrium, stage._solid_anchor, anchor=True)
            del stage._solid_anchor, stage._solid_messages
    except (RuntimeError, ValueError) as error:
        if hasattr(stage, "_solid_messages"):
            raise ValueError(f"{stage._solid_messages} {error}") from error
        raise


def install_sinks(
    unit: Any, liquid: str, solids: Sequence[eq.Solid], names: Mapping[str, str], masses: Mapping[str, float] | None
) -> None:
    """Subtract each formula species exactly once, in the transformed liquid balance."""
    balances = getattr(unit, liquid + "_material_balance")
    for (t, e), stage in unit.equilibrium_stages.items():
        for j, native in names.items():
            removal = stage.solid_removal
            terms = [
                nu * ((removal[solid.name] if removal.is_indexed() else removal) - stage.solid_inflow[solid.name])
                for solid in solids if (nu := solid.formula.get(native))
            ]
            if terms:
                row = balances[t, e, j]
                lhs, rhs = row.expr.args
                scale = iscale.get_constraint_transform_applied_scaling_factor(row, default=1)
                sink = sum(terms)
                if masses is not None:
                    sink *= masses[j] * MOLAR_MASS
                row.set_value(lhs == rhs - scale * u.convert(sink, u.get_units(rhs)))


def audit_solid(block: Any) -> dict[str, Any]:
    """Check the attached branch at the solution, without solving a suppressed split."""
    rows, cfg = block._equilibrium, block.config
    stage = block.parent_block()
    if any(not isfinite(value(n)) or value(n) < 0 for n in stage.solid_inflow.values()):
        return {"status": "failed", "message": "Invalid incoming solid flow"}
    if stage.solid_removal.is_indexed():
        replay: dict[str, Any] = {"status": "failed"}
        try:
            block._check_charge()
            result = eq.solve_equilibrium(cfg.model, rows.problem_at_inputs(rows.problem))
            if not result.success:
                raise ValueError(result.message)
            actual = {s: value(block.outputs["solid_amount", s]) for s in rows.solids}
            entries = candidate_audit(result, actual, sum(value(n) for n in block._composition.weights.values()))
            replay["candidates"] = entries
            if any(entry["status"] != "passed" for entry in entries.values()):
                raise ValueError(f"Candidate solid complementarity failed: {entries}")
            _compare(block, result, anchor=False)
            replay.update(status="passed", replay="same")
        except (ValueError, RuntimeError) as error:
            replay["message"] = str(error)
        return replay
    present = bool(rows.solids) and not cfg.candidate_solids
    removal = value(block.parent_block().solid_removal)
    report: dict[str, Any] = {
        "branch": "present" if present else "absent", "removal": removal, "replay": "not required",
    }
    try:
        block._check_charge()
        if present:
            report["replay"] = "failed"
            result = eq.solve_equilibrium(cfg.model, rows.problem_at_inputs(rows.problem))
            report["message"] = result.message
            report["index"] = _occupied_index(block, result)
            if not removal > 0:
                raise ValueError(f"Expected positive solid removal, got {removal:g} mol/s")
            _compare(block, result, anchor=False)
            report["replay"] = "same"
        else:
            if rows.solids:
                # The v10 caloric record retains the solid reference, even when its outlet is fixed absent.
                native = eq.solve_equilibrium(cfg.model, rows.problem_at_inputs(rows.problem))
                if not native.success or native.solid_amounts[0] > 0:
                    raise ValueError(f"Expected absent solid on replay: {native.message}")
                report["replay"] = "same"
            phase = next(p.name for p in rows.problem.phases if p.kind == "liquid")
            liquid = {
                cfg.species[j]: value(to_molar_flow(flow, j, cfg.outlet_molar_masses))
                for (p, j), flow in _outlets(block).items() if p == phase
            }
            report["index"] = _index(block, dict.fromkeys(rows.ids, 0.0) | liquid)
            if report["index"] > SATURATION_THRESHOLD or removal != 0:
                raise ValueError(f"Absent solid at index {report['index']:g}, removal {removal:g} mol/s")
        report["status"] = "passed"
    except (ValueError, RuntimeError) as error:
        report.update(status="failed", message=f"{error} {report.get('message', '')}".strip())
    return report


def check_solid_branches(blk: Any) -> None:
    """Replay candidate complementarity or verify the fixed legacy branch. Read-only."""
    for block in blk.block_data_objects(active=True, descend_into=True):
        if isinstance(block, EpcsaftBlockData) and block._stage_flows and block.config.solids:
            report = audit_solid(block)
            if report["status"] == "failed":
                raise SaturationBranchError(f"{block.name}: {report['message']}. Rebuild from the solved flows.")
