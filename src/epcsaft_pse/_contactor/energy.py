"""Stage energy balance of ``energy=True`` on the Engine's single enthalpy basis."""

from collections.abc import Mapping
from typing import Any

from epcsaft import Mixture
from epcsaft import equilibrium as eq
from idaes.core.util import scaling as iscale  # type: ignore[import-untyped]
from pyomo.core.expr.visitor import identify_variables  # type: ignore[import-untyped]
from pyomo.environ import Constraint, Var, value  # type: ignore[import-untyped]
from pyomo.environ import units as u

from ..block import EpcsaftBlock
from .flows import MOLAR_FLOW

_G1 = (
    "a live composition coordinate at exact zero has no Engine derivatives (G1, tannerpolley/epcsaft#516). "
    "Seed it strictly positive, or fix it at 0 to make it a structural zero"
)


def require_nonreactive(problem: eq.Problem) -> None:
    if problem.reactions:
        # Row-1 inlet enthalpies plus a reactive stage record would count the reaction enthalpy twice.
        raise ValueError("energy=True supports nonreactive stages only; reactive stage energy (S4c-2) is deferred")


def free_stage_temperature(aq_out: Any) -> Any:
    stage_t = getattr(aq_out, "temperature", None)
    if stage_t is None or not stage_t.is_variable_type():
        raise ValueError("energy=True requires an aqueous outlet temperature Var as the stage temperature")
    return stage_t


def system_enthalpy_output(stage: Any) -> dict[tuple[str, None], Any]:
    stage.system_enthalpy = Var(units=u.W, initialize=0.0, doc="Equilibrium system enthalpy of the stage feed")
    return {("system_enthalpy", None): stage.system_enthalpy}


def _inlet_enthalpy(
    stage: Any,
    name: str,
    state: Any,
    phase: str,
    model: Mixture,
    names: Mapping[str, str],
    counter_ion: str | None,
    *,
    derivatives: str = "exact",
    charge_tolerance: float | None = None,
) -> Any:
    """Σ_j n_j h_row1(T_in, P_in, x_in) of one inlet liquid, W, on the full model record.

    A species fixed at exact zero, or outside the stream, enters the full model record as the constant 0
    (a structural zero): it is not a coordinate, so live T, P and neutral species have derivatives.
    On an electrolyte model, combining a structurally zero ion with a live ion is refused at build time
    (Engine G1, tannerpolley/epcsaft#516).
    """
    for attr in ("temperature", "pressure"):
        if getattr(state, attr, None) is None:
            raise ValueError(f"{state.name} needs {attr} for the energy=True inlet enthalpy")
    charges = dict(zip(model.component_ids, model.parameters.charge_numbers, strict=True))
    flows, present = {}, set()
    zero_ions, live_ions = [], []
    for j in names:
        term = u.convert(state.get_material_flow_terms(phase, j), MOLAR_FLOW) if j in state.component_list else None
        live = term is not None and any(True for _ in identify_variables(term, include_fixed=False))
        charged = charges[names[j]] != 0
        if term is not None and value(term) != 0:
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
    if zero_ions and live_ions:
        raise ValueError(
            f"{state.name}: structurally zero ion(s) {sorted(zero_ions)} with live ion(s) {sorted(live_ions)} "
            f"fail Engine derivatives; {_G1}"
        )
    extra: dict[str, Any] = {}
    if charge_tolerance is not None:
        extra["charge_tolerance"] = charge_tolerance
    block = EpcsaftBlock(
        model=model,
        state={"temperature": state.temperature, "pressure": state.pressure},
        composition=flows,
        species=names,
        basis="molar_flow",
        counter_ion=counter_ion if counter_ion in present else None,
        derivatives=derivatives,
        _allow_uneliminated_charge=True,
        outputs={("molar_enthalpy", None): None},
        **extra,
    )
    stage.add_component(name, block)
    block.initialize()
    return sum(flows.values()) * block.outputs["molar_enthalpy", None]


def close_energy_balance(
    stage: Any,
    states: Mapping[str, tuple[Any, Any, Any]],
    *,
    phases: Mapping[str, str],
    model: Mixture,
    names: Mapping[str, str],
    counter_ion: str | None,
    options: Mapping[str, Any],
) -> None:
    """Add stage.heat_duty (W, fixed at 0) and Σ inlet enthalpy + heat_duty == system_enthalpy."""
    inlet_derivatives = options.get("derivatives", "exact")
    inlet_charge_tol = options.get("charge_tolerance")
    inflow = [
        _inlet_enthalpy(
            stage,
            f"{s}_{kind}_enthalpy",
            state,
            phases[s],
            model,
            names,
            counter_ion,
            derivatives=inlet_derivatives,
            charge_tolerance=inlet_charge_tol,
        )
        for s, (inlet, _, side) in states.items()
        for kind, state in (("inlet", inlet), ("side", side))
        if state is not None
    ]
    stage.heat_duty = Var(units=u.W, initialize=0.0, doc="Heat added to the stage")
    stage.heat_duty.fix(0.0)
    stage.energy_balance = Constraint(expr=sum(inflow) + stage.heat_duty == stage.system_enthalpy)
    enthalpy = abs(value(stage.system_enthalpy))
    iscale.set_scaling_factor(stage.energy_balance, 1 / enthalpy if enthalpy else 1.0)
