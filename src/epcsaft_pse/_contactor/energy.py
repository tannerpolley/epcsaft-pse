"""Stage balances with common-reference system and reactive liquid outlet enthalpies."""

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from epcsaft import (
    GAS_CONSTANT_J_PER_MOL_K,
    IdealCorrelation,
    IdealDIPPR107,
    IdealInterval,
    IdealNASA7,
    IdealNASA9,
    IdealPolynomial,
    IdealShomate,
    Mixture,
    Parameters,
    Pure,
    ThermochemistryRecord,
)
from epcsaft import equilibrium as eq
from epcsaft.eos import property_asl_record
from idaes.core.util import scaling as iscale  # type: ignore[import-untyped]
from pyomo.core.expr.visitor import identify_variables  # type: ignore[import-untyped]
from pyomo.environ import Block, Constraint, Param, Var, value  # type: ignore[import-untyped]
from pyomo.environ import units as u

from .._capabilities import supports_phase_enthalpy, supports_zero_weight_properties
from ..block import EpcsaftBlock, EpcsaftBlockData
from ..composition import Composition, elimination_coefficients, magnitude
from .flows import MOLAR_FLOW, to_molar_flow
from .streams import fluid_phases

_G1 = (
    "this zero coordinate lacks Engine derivative support (G1, tannerpolley/epcsaft#516). "
    "Seed it strictly positive, or fix it at 0 to make it a structural zero"
)
_IDEAL_FORMS: dict[str, tuple[Any, int]] = {
    "polynomial": (IdealPolynomial, 3),
    "shomate": (IdealShomate, 1),
    "nasa7": (IdealNASA7, 0),
    "nasa9": (IdealNASA9, 0),
    "dippr107": (IdealDIPPR107, 3),
}


def admit_energy_phases(problem: eq.Problem) -> Sequence[eq.Phase]:
    """Reactive LL needs each liquid's extensive enthalpy on the joint equilibrium reference."""
    declared = fluid_phases(problem)
    if all(p.kind == "liquid" for p in declared) and problem.reactions and not supports_phase_enthalpy():
        raise ValueError("This Engine supports nonreactive stages only for LL energy (S4c-2 needs phase_enthalpy)")
    if problem.reactions:
        liquids = [p for p in declared if p.kind == "liquid"]
        for idx, reaction in enumerate(problem.reactions):
            r_name = reaction.name or idx
            for sp, coeff in reaction.stoichiometry.items():
                for liq in liquids:
                    if coeff and sp not in (liq.support or ()):
                        raise ValueError(
                            f"Reaction {r_name!r} species {sp!r} must belong to declared liquid support {liq.name!r}"
                        )
    return declared


def free_stage_temperature(primary_out: Any, secondary_out: Any = None) -> Any:
    stage_t = getattr(primary_out, "temperature", None)
    if stage_t is None or not stage_t.is_variable_type():
        raise ValueError("energy=True requires an outlet temperature Var as the stage temperature")
    if stage_t.fixed:
        raise ValueError(
            f"{stage_t.name} must be unfixed before adapt_mscontactor(..., energy=True); "
            "fix it after attachment when solving for heat_duty"
        )
    if secondary_out is not None:
        other_t = getattr(secondary_out, "temperature", None)
        if other_t is not None and (not other_t.is_variable_type() or other_t.fixed):
            raise ValueError(f"{other_t.name} must be an unfixed temperature Var when energy=True")
    return stage_t


def energy_outputs(stage: Any, problem: eq.Problem, native_phase: Mapping[str, str], *, solids: bool = False) -> dict[Any, Any]:
    stage.system_enthalpy = Var(units=u.W, initialize=0.0, doc="Equilibrium system enthalpy of the stage feed")
    outputs: dict[Any, Any] = {("system_enthalpy", None): stage.system_enthalpy}
    if solids or (problem.reactions and all(p.kind == "liquid" for p in fluid_phases(problem))):
        stage.phase_enthalpy = Var(list(native_phase), units=u.W, initialize=0.0)
        for stream, phase in native_phase.items():
            outputs["phase_enthalpy", phase] = stage.phase_enthalpy[stream]
    return outputs


def check_reactive_inlets(model: Any) -> None:
    """Verify fixed single-phase reactive inlets were not unfixed or mutated after attachment. Read-only."""
    for b in model.block_data_objects(active=True, descend_into=True):
        if (guard := b.__dict__.get("_reactive_inlet_guard")) is not None:
            guard()


def precheck_energy_inlets(
    stage_order: Sequence[tuple[Any, Any]],
    states_by_stage: Mapping[tuple[Any, Any], Mapping[str, tuple[Any, Any, Any]]],
    *,
    phases: Mapping[str, str],
    names: Mapping[str, str],
    molar_masses: Mapping[str, float] | None,
    reactive_liquids: Sequence[str] = (),
) -> None:
    """Check incoming energy states before stage initialization overwrites outlets."""
    internal = {id(out) for states in states_by_stage.values() for _, out, _ in states.values()}
    for t, e in stage_order:
        for s, (inlet, _, side) in states_by_stage[t, e].items():
            phase = phases[s]
            for st in (inlet, side):
                if st is None:
                    continue
                for attr in ("temperature", "pressure"):
                    if getattr(st, attr, None) is None:
                        raise ValueError(f"{st.name} needs {attr} for the energy=True inlet enthalpy")
                # A reactive LL interstage inlet uses the upstream equilibrium row directly.
                routed = s in reactive_liquids and id(st) in internal and len(reactive_liquids) == 2
                total_flow = 0.0
                for j in names:
                    if j not in st.component_list:
                        continue
                    term = to_molar_flow(st.get_material_flow_terms(phase, j), j, molar_masses)
                    val_j = float(value(term))
                    if not math.isfinite(val_j) or val_j < 0.0:
                        raise ValueError(
                            f"{st.name}: species {j} flow must be finite and nonnegative, got {val_j:g} mol/s"
                        )
                    if val_j == 0.0 and not routed and not supports_zero_weight_properties() and any(
                        True for _ in identify_variables(term, include_fixed=False)
                    ):
                        raise ValueError(f"{st.name}: present free species {j} is initialized at 0; {_G1}")
                    if s in reactive_liquids and id(st) not in internal and any(
                        True for _ in identify_variables(term, include_fixed=False)
                    ):
                        raise ValueError(f"{st.name}: single-phase reactive inlet flow must be fixed")
                    total_flow += val_j
                if not math.isfinite(total_flow) or total_flow <= 0.0:
                    raise ValueError(f"{st.name}: energy=True inlet requires positive total flow")


def _read_netstrings(text: str) -> list[str]:
    out: list[str] = []
    pos, n = 0, len(text)
    while pos < n:
        colon = text.index(":", pos)
        length = int(text[pos:colon])
        out.append(text[colon + 1 : colon + 1 + length])
        pos = colon + 1 + length + 1
    return out


def _subset_thermochemistry(
    record_text: str, component_ids: Sequence[str], subset: Sequence[str]
) -> ThermochemistryRecord | None:
    tokens = iter(_read_netstrings(record_text))
    while next(tokens) != "active_parameters":
        pass
    for _ in range(int(next(tokens))):
        next(tokens)
        for _ in range(int(next(tokens))):
            next(tokens)
    if not int(next(tokens)):
        return None
    if next(tokens) != "standard_pressure":
        raise ValueError("Unexpected ASL property thermochemistry header")
    p0 = float.fromhex(next(tokens))
    if next(tokens) != "component_intervals":
        raise ValueError("Unexpected ASL property thermochemistry intervals field")
    n_comp = int(next(tokens))
    all_intervals: list[list[IdealInterval]] = []
    for _ in range(n_comp):
        intervals: list[IdealInterval] = []
        for _ in range(int(next(tokens))):
            lo, hi = float.fromhex(next(tokens)), float.fromhex(next(tokens))
            lo_inc, hi_inc = bool(int(next(tokens))), bool(int(next(tokens)))
            source_p, tag = float.fromhex(next(tokens)), next(tokens)
            coeffs = [float.fromhex(next(tokens)) for _ in range(int(next(tokens)))]
            anchors = [float.fromhex(next(tokens)) for _ in range(int(next(tokens)))]
            form_cls, expected_anchors = _IDEAL_FORMS[tag]
            if len(anchors) != expected_anchors:
                raise ValueError(f"Invalid anchor count for {tag} thermochemistry interval")
            intervals.append(
                IdealInterval(lo, hi, lo_inc, hi_inc, IdealCorrelation(form_cls(coeffs, *anchors), source_p))
            )
        all_intervals.append(intervals)
    index_by_id = {cid: idx for idx, cid in enumerate(component_ids)}
    return ThermochemistryRecord(p0, [all_intervals[index_by_id[cid]] for cid in subset])


def _neutral_vapor_model(model: Mixture, support: tuple[str, ...]) -> Mixture:
    if not any(model.parameters.charge_numbers) and tuple(model.component_ids) == support:
        return model
    thermo = _subset_thermochemistry(property_asl_record(model), model.component_ids, support)
    source = getattr(model.parameters, "_source", None)
    if source is None:
        raise ValueError("Compatible neutral vapor record requires parameters loaded from a retained source")
    params = Parameters.from_mapping(source[0], components=support)
    if len(support) == 1:
        return Pure(params, thermochemistry=thermo)
    return Mixture(params, thermochemistry=thermo)


def _inlet_enthalpy(
    stage: Any,
    name: str,
    state: Any,
    phase: str,
    model: Mixture,
    names: Mapping[str, str],
    counter_ion: str | None,
    *,
    phase_kind: str = "liquid",
    molar_masses: Mapping[str, float] | None = None,
    derivatives: str = "exact",
    charge_tolerance: float | None = None,
) -> Any:
    """Σ_j n_j h_row1(T_in, P_in, x_in) of one nonreactive liquid or neutral vapor stream, W.

    Retain zero flows in the Engine chart when it supports zero-weight actions.
    On the floor Engine, fixed zeros are structural omissions and a missing ion
    cannot be combined with live ions.
    """
    for attr in ("temperature", "pressure"):
        if getattr(state, attr, None) is None:
            raise ValueError(f"{state.name} needs {attr} for the energy=True inlet enthalpy")
    charges = dict(zip(model.component_ids, model.parameters.charge_numbers, strict=True))
    flows, present = {}, set()
    zero_support = supports_zero_weight_properties()
    zero_ions, live_ions = [], []
    for j in names:
        term = (
            to_molar_flow(state.get_material_flow_terms(phase, j), j, molar_masses)
            if j in state.component_list
            else None
        )
        live = term is not None and any(True for _ in identify_variables(term, include_fixed=False))
        charged = charges[names[j]] != 0
        if term is not None and (value(term) != 0 or zero_support):
            flows[j] = term
            present.add(j)
            if charged and live:
                live_ions.append(j)
        elif live:
            raise ValueError(f"{state.name}: present free species {j} is initialized at 0; {_G1}")
        else:
            flows[j] = 0 * MOLAR_FLOW
            if charged:
                zero_ions.append(j)
    if zero_support and live_ions and not any(value(flows[j]) > 0 and charges[names[j]] for j in present):
        raise ValueError(f"{state.name}: live ion insertion at zero ionic strength is singular")
    if not present or not sum(value(term) for term in flows.values()) > 0:
        raise ValueError(f"{state.name}: energy=True inlet requires positive total flow")
    if zero_ions and live_ions and not zero_support:
        raise ValueError(
            f"{state.name}: structurally zero ion(s) {sorted(zero_ions)} with live ion(s) {sorted(live_ions)} "
            f"fail Engine derivatives; {_G1}"
        )
    extra: dict[str, Any] = {}
    if charge_tolerance is not None:
        extra["charge_tolerance"] = charge_tolerance
    block = EpcsaftBlock(
        model=model,
        phase=phase_kind,
        state={"temperature": state.temperature, "pressure": state.pressure},
        composition=flows,
        species=names,
        basis="molar_flow",
        counter_ion=counter_ion if counter_ion in present else None,
        derivatives=derivatives,
        _allow_uneliminated_charge=True,
        ion_floor=None if zero_support else EpcsaftBlockData.CONFIG["ion_floor"],
        outputs={("molar_enthalpy", None): None},
        **extra,
    )
    stage.add_component(name, block)
    block.initialize()
    mol_key = ("molar_enthalpy", None)
    h_mol = abs(float(value(block.outputs[mol_key])))
    rt_mol = GAS_CONSTANT_J_PER_MOL_K * float(value(block._state[0]))
    _transform_output_row(block, mol_key, 1.0 / max(h_mol, rt_mol))
    return sum(flows.values()) * block.outputs[mol_key]


def _transform_output_row(block: Any, key: Any, scale: float) -> None:
    row = block.output_constraints[key]
    iscale.set_scaling_factor(block.outputs[key], scale)
    iscale.constraint_scaling_transform(row, scale)
    iscale.set_scaling_factor(row, 1.0)
    block._auto_scaling.pop(key, None)
    block._auto_row_scaling.pop(key, None)


def _status_snake(status: Any) -> str:
    label = getattr(status, "name", str(status))
    return re.sub(r"(?<!^)(?=[A-Z])", "_", label).lower()


def _reactive_liquid_inlet_enthalpy(
    stage: Any,
    name: str,
    state: Any,
    phase: str,
    model: Mixture,
    problem: eq.Problem,
    liq_phase: eq.Phase,
    names: Mapping[str, str],
    counter_ion: str | None,
    *,
    molar_masses: Mapping[str, float] | None = None,
    charge_tolerance: float | None = None,
    effective_pressure: Any = None,
) -> Any:
    """Evaluate fixed single-phase reactive liquid ``SystemEnthalpy`` (W) from direct electroneutral amounts."""
    for attr in ("temperature", "pressure"):
        if getattr(state, attr, None) is None:
            raise ValueError(f"{state.name} needs {attr} for the energy=True inlet enthalpy")
    assert liq_phase.support is not None
    liq_set = set(liq_phase.support)
    all_ids = tuple(model.component_ids)
    inv_names = {native: fs for fs, native in names.items()}
    fs_keys = tuple(inv_names[cid] for cid in all_ids)
    z_list = list(model.parameters.charge_numbers)
    charges = dict(zip(all_ids, z_list, strict=True))
    fs_charges = dict(zip(fs_keys, z_list, strict=True))

    raw_flows: list[Any] = []
    flow_terms_in_stream: list[Any] = []
    for cid in all_ids:
        j = inv_names[cid]
        if j in state.component_list:
            term = to_molar_flow(state.get_material_flow_terms(phase, j), j, molar_masses)
            flow_terms_in_stream.append(term)
            live_j = any(True for _ in identify_variables(term, include_fixed=False))
            val_j = float(value(term))
            if not math.isfinite(val_j) or val_j < 0.0:
                raise ValueError(f"{state.name}: species {j} flow must be finite and nonnegative, got {val_j:g} mol/s")
            if val_j == 0.0 and live_j and not supports_zero_weight_properties():
                raise ValueError(f"{state.name}: present free species {j} is initialized at 0; {_G1}")
            raw_flows.append(term)
        else:
            raw_flows.append(0 * MOLAR_FLOW)

    default_charge_tol = float(EpcsaftBlockData.CONFIG["charge_tolerance"])
    tol = default_charge_tol if charge_tolerance is None else float(charge_tolerance)
    if not math.isfinite(tol) or tol < 0.0:
        raise ValueError("charge_tolerance must be finite and nonnegative")

    ci_idx: int | None = None
    w_exprs = list(raw_flows)
    if any(z_list):
        if counter_ion is None or counter_ion not in names or charges[names[counter_ion]] == 0:
            raise ValueError("A charged model requires counter_ion naming a charged flowsheet species")
        ci_native = names[counter_ion]
        ci_idx = all_ids.index(ci_native)
        elim = elimination_coefficients(charges, ci_native)
        w_exprs[ci_idx] = sum((coeff * raw_flows[all_ids.index(k)] for k, coeff in elim.items()), 0 * MOLAR_FLOW)
    elif counter_ion is not None:
        raise ValueError("counter_ion requires a charged model")

    comp = Composition(
        fs_keys,
        dict(zip(fs_keys, raw_flows, strict=True)),
        dict(zip(fs_keys, w_exprs, strict=True)),
        fs_charges,
        counter_ion if ci_idx is not None else None,
    )

    def _check_inlet_flows() -> tuple[tuple[float, ...], tuple[float, ...]]:
        raw_vals: list[float] = []
        for j_key, term in zip(fs_keys, raw_flows, strict=True):
            v_i = float(value(term))
            if not math.isfinite(v_i) or v_i < 0.0:
                raise ValueError(
                    f"{state.name}: species {j_key} flow must be finite and nonnegative, got {v_i:g} mol/s"
                )
            raw_vals.append(v_i)
        if comp.counter_ion is not None:
            delta = comp.imbalance()
            if not delta <= tol:
                raise ValueError(
                    f"{state.name}: Charge imbalance for {comp.counter_ion}: {delta:g} exceeds charge_tolerance {tol:g}"
                )
            eliminated = float(value(comp.weights[comp.counter_ion]))
            if not math.isfinite(eliminated) or eliminated < 0.0:
                raise ValueError(f"{state.name}: Negative eliminated weight for {comp.counter_ion}: {eliminated:g}")
        weights: list[float] = []
        for cid, j_key, w_expr in zip(all_ids, fs_keys, w_exprs, strict=True):
            w_i = float(value(w_expr))
            if not math.isfinite(w_i) or w_i < 0.0:
                raise ValueError(
                    f"{state.name}: species {j_key} weight must be finite and nonnegative, got {w_i:g} mol/s"
                )
            if w_i > 0.0 and cid not in liq_set:
                raise ValueError(
                    f"{state.name}: positive weight for {j_key} ({cid}) outside declared liquid support {liq_phase.name!r}"
                )
            weights.append(w_i)
        total_flow = math.fsum(weights)
        if not math.isfinite(total_flow) or total_flow <= 0.0:
            raise ValueError(f"{state.name}: energy=True inlet requires positive total flow")
        return tuple(weights), tuple(raw_vals)

    saved_weights, saved_raw = _check_inlet_flows()

    p_source = state.pressure if effective_pressure is None else effective_pressure
    t_expr = magnitude(state.temperature, u.K)
    p_expr = magnitude(p_source, u.Pa)
    for label, expr in (("temperature", t_expr), ("pressure", p_expr), *(("flow", f) for f in flow_terms_in_stream)):
        if any(True for _ in identify_variables(expr, include_fixed=False)):
            raise ValueError(
                f"{state.name}: single-phase reactive inlet {label} must be fixed "
                "(a single reactive liquid without solids has no ASL equilibrium record)"
            )

    t_val = float(value(t_expr))
    p_val = float(value(p_expr))
    if not math.isfinite(t_val) or t_val <= 0.0 or not math.isfinite(p_val) or p_val <= 0.0:
        raise ValueError(f"{state.name}: temperature ({t_val:g} K) and pressure ({p_val:g} Pa) must be positive")

    feed_map = dict(zip(all_ids, saved_weights, strict=True))
    liq_problem = replace(problem, T=t_val, P=p_val, feed=eq.Amounts(feed_map), phases=[liq_phase])
    central = eq.solve_equilibrium(model, liq_problem)
    if not central.success or central.phase_count != 1:
        raise RuntimeError(f"{state.name}: single-phase reactive inlet equilibrium failed: {central.message}")
    request = eq.SolvedStateActionRequest(
        [eq.SolvedStateObservable(eq.SolvedStateObservableKind.SystemEnthalpy)],
        [eq.SolvedStateActionDirection(0.0, 0.0, [0.0] * len(all_ids), [0.0] * len(model.active_parameter_values))],
    )
    (action,) = eq.solved_state_actions(eq.compile_problem(model, liq_problem), central, request).results
    if action.status != eq.SolvedStateActionStatus.Available or action.value is None or not math.isfinite(action.value):
        detail = f": {action.diagnostic_message}" if getattr(action, "diagnostic_message", None) else ""
        raise RuntimeError(f"{state.name}: epcsaft_equilibrium:{_status_snake(action.status)}:system.enthalpy{detail}")

    holder = Block(concrete=True)
    holder.enthalpy = Param(initialize=float(action.value), units=u.W, mutable=True)

    def _guard() -> None:
        for label, expr in (("temperature", t_expr), ("pressure", p_expr), *(("flow", f) for f in flow_terms_in_stream)):
            if any(True for _ in identify_variables(expr, include_fixed=False)):
                raise ValueError(f"{state.name}: single-phase reactive inlet {label} was unfixed after attachment")
        cur_weights, cur_raw = _check_inlet_flows()
        cur_t, cur_p = float(value(t_expr)), float(value(p_expr))
        if cur_t != t_val or cur_p != p_val:
            raise ValueError(
                f"{state.name}: single-phase reactive inlet (T, P)=({cur_t:g} K, {cur_p:g} Pa) "
                f"differs from attached ({t_val:g} K, {p_val:g} Pa)"
            )
        for cid, cur_w, ref_w in zip(all_ids, cur_weights, saved_weights, strict=True):
            if cur_w != ref_w:
                raise ValueError(
                    f"{state.name}: single-phase reactive inlet weight {cid}={cur_w:g} mol/s "
                    f"differs from attached {ref_w:g} mol/s"
                )
        for j_key, cur_r, ref_r in zip(fs_keys, cur_raw, saved_raw, strict=True):
            if cur_r != ref_r:
                raise ValueError(
                    f"{state.name}: single-phase reactive inlet flow {j_key}={cur_r:g} mol/s "
                    f"differs from attached {ref_r:g} mol/s"
                )

    holder.__dict__["_reactive_inlet_guard"] = _guard
    stage.add_component(name, holder)
    return holder.enthalpy


def close_stage_energy_balances(
    stages: Any,
    stage_order: Sequence[tuple[Any, Any]],
    states_by_stage: Mapping[tuple[Any, Any], Mapping[str, tuple[Any, Any, Any]]],
    *,
    solids: Sequence[eq.Solid],
    pressure_owner: str | None,
    stage_pressure_exprs: Mapping[tuple[Any, Any], Any],
    native_phase: Mapping[str, str],
    phases: Mapping[str, str],
    model: Mixture,
    problem: eq.Problem,
    names: Mapping[str, str],
    molar_masses: Mapping[str, float] | None,
    counter_ion: str | None,
    options: Mapping[str, Any],
) -> None:
    """Close one balance per stage on the Engine reference, using explicit outlet terms for reactive LL."""
    inlet_derivatives = options.get("derivatives", "exact")
    inlet_charge_tol = options.get("charge_tolerance")
    declared = {p.name: p for p in admit_energy_phases(problem)}
    inv_names = {native: fs for fs, native in names.items()}

    vapor_models: dict[str, tuple[Mixture, dict[str, str]]] = {}
    for s, eng_name in native_phase.items():
        phase_decl = declared[eng_name]
        if phase_decl.kind == "vapor":
            assert phase_decl.support is not None
            support = tuple(phase_decl.support)
            vapor_models[s] = (
                _neutral_vapor_model(model, support),
                {inv_names[cid]: cid for cid in support},
            )

    common_reference = bool(problem.reactions or solids)
    if solids:
        problem = replace(problem, solids=[replace(s, amount=eq.Pinned(0)) for s in solids])
    vap_stream = next((s for s, eng in native_phase.items() if declared[eng].kind == "vapor" and common_reference), None)

    outlet_stage = {
        (t, s, id(outlet)): stages[t, e]
        for (t, e), st_map in states_by_stage.items()
        for s, (_, outlet, _) in st_map.items() if common_reference
    }

    vapor_enthalpy_cache: dict[int, Any] = {}

    def eval_vapor(holder_stage: Any, attr_name: str, stream_name: str, v_state: Any) -> Any:
        cached = vapor_enthalpy_cache.get(id(v_state))
        if cached is not None:
            return cached
        v_model, v_names = vapor_models[stream_name]
        expr = _inlet_enthalpy(
            holder_stage,
            attr_name,
            v_state,
            phases[stream_name],
            v_model,
            v_names,
            None,
            phase_kind="vapor",
            molar_masses=molar_masses,
            derivatives=inlet_derivatives,
        )
        vapor_enthalpy_cache[id(v_state)] = expr
        return expr

    if vap_stream is not None and not solids:
        for t, e in stage_order:
            stage = stages[t, e]
            v_in, _, v_side = states_by_stage[t, e][vap_stream]
            for kind, st in (("inlet", v_in), ("side", v_side)):
                if st is not None:
                    eval_vapor(stage, f"{vap_stream}_{kind}_enthalpy", vap_stream, st)

    for t, e in stage_order:
        stage = stages[t, e]
        states = states_by_stage[t, e]
        inflow: list[Any] = [stage.solid_inlet_enthalpy] if solids else []
        for s, (inlet, _, side) in states.items():
            phase_decl = declared[native_phase[s]]
            for kind, st in (("inlet", inlet), ("side", side)):
                if st is None:
                    continue
                prev_stage = outlet_stage.get((t, s, id(st))) if kind == "inlet" else None
                if solids and prev_stage is not None:
                    inflow.append(prev_stage.phase_enthalpy[s])
                elif phase_decl.kind == "vapor":
                    inflow.append(eval_vapor(stage, f"{s}_{kind}_enthalpy", s, st))
                elif common_reference:
                    if prev_stage is not None and vap_stream is None:
                        inflow.append(prev_stage.phase_enthalpy[s])
                    elif prev_stage is not None:
                        for j in names:
                            if j not in st.component_list:
                                continue
                            term = to_molar_flow(st.get_material_flow_terms(phases[s], j), j, molar_masses)
                            if value(term) == 0 and not supports_zero_weight_properties() and any(
                                True for _ in identify_variables(term, include_fixed=False)
                            ):
                                raise ValueError(f"{st.name}: present free species {j} is initialized at 0; {_G1}")
                        assert vap_stream is not None
                        prev_vap_out = states_by_stage[prev_stage.index()][vap_stream][1]
                        h_prev_vap = eval_vapor(
                            prev_stage, f"{vap_stream}_outlet_enthalpy", vap_stream, prev_vap_out
                        )
                        inflow.append(prev_stage.system_enthalpy - h_prev_vap)
                    else:
                        eff_p = (
                            stage_pressure_exprs[t, e]
                            if (kind == "side" and s == pressure_owner)
                            else None
                        )
                        inflow.append(
                            _reactive_liquid_inlet_enthalpy(
                                stage,
                                f"{s}_{kind}_enthalpy",
                                st,
                                phases[s],
                                model,
                                problem,
                                phase_decl,
                                names,
                                counter_ion,
                                molar_masses=molar_masses,
                                charge_tolerance=inlet_charge_tol,
                                effective_pressure=eff_p,
                            )
                        )
                else:
                    inflow.append(
                        _inlet_enthalpy(
                            stage,
                            f"{s}_{kind}_enthalpy",
                            st,
                            phases[s],
                            model,
                            names,
                            counter_ion,
                            phase_kind="liquid",
                            molar_masses=molar_masses,
                            derivatives=inlet_derivatives,
                            charge_tolerance=inlet_charge_tol,
                        )
                    )
        stage.heat_duty = Var(units=u.W, initialize=0.0, doc="Heat added to the stage")
        stage.heat_duty.fix(0.0)
        phase_h = stage.component("phase_enthalpy")
        outflow = sum(phase_h.values()) if phase_h is not None and not solids else stage.system_enthalpy
        stage.energy_balance = Constraint(expr=sum(inflow) + stage.heat_duty == outflow)
        n_stage = math.fsum(float(value(w)) for w in stage.equilibrium._composition.weights.values())
        rt_stage = n_stage * GAS_CONSTANT_J_PER_MOL_K * float(value(stage.equilibrium._state[0]))
        enthalpy = max(*(abs(float(value(term))) for term in (*inflow, stage.system_enthalpy)), rt_stage)
        scale = 1.0 / enthalpy
        iscale.set_scaling_factor(stage.heat_duty, scale)
        iscale.constraint_scaling_transform(stage.energy_balance, scale)
        iscale.set_scaling_factor(stage.energy_balance, 1.0)
        _transform_output_row(stage.equilibrium, ("system_enthalpy", None), scale)
        for solid in solids:
            if ("solid_enthalpy", solid.name) in stage.equilibrium.outputs:
                _transform_output_row(stage.equilibrium, ("solid_enthalpy", solid.name), scale)
        if phase_h is not None:
            for phase in native_phase.values():
                _transform_output_row(stage.equilibrium, ("phase_enthalpy", phase), scale)
