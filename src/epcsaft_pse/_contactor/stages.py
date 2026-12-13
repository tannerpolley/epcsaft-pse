"""Stage blocks: one equilibrium block per (time, element) with its state bindings."""

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import product
from math import isclose
from typing import TYPE_CHECKING, Any

import numpy as np
from epcsaft import Mixture
from epcsaft import equilibrium as eq
from idaes.core import FlowDirection, ProcessBlock, declare_process_block_class  # type: ignore[import-untyped]
from idaes.core.util import scaling as iscale  # type: ignore[import-untyped]
from idaes.models.unit_models.mscontactor import _get_state_blocks  # type: ignore[import-untyped]
from pyomo.common.config import ConfigValue  # type: ignore[import-untyped]
from pyomo.environ import Block, Constraint, value  # type: ignore[import-untyped]
from pyomo.environ import units as u
from pyomo.util.check_units import check_units_equivalent  # type: ignore[import-untyped]

from ..block import EpcsaftBlockData
from ..equilibrium import AMOUNT_RTOL
from .energy import close_energy_balance, free_stage_temperature, system_enthalpy_output
from .flows import MOLAR_FLOW, stage_flows
from .imposed_rows import Pair

if TYPE_CHECKING:

    class _StageEquilibrium(ProcessBlock): ...


@declare_process_block_class("_StageEquilibrium")
class _StageEquilibriumData(EpcsaftBlockData):
    _stage_flows = True
    CONFIG = EpcsaftBlockData.CONFIG()
    CONFIG.declare("conserved_outlets", ConfigValue())

    def build(self) -> None:
        super().build()
        assert self._equilibrium is not None
        self.conserved = {
            pair: (outlet, self._equilibrium.row(("phase_comp_amount", pair)))
            for pair, outlet in self.config.conserved_outlets.items()
        }

    def initialize(self) -> None:
        try:
            super().initialize()
            for outlet, callback in self.conserved.values():
                if outlet.is_variable_type():
                    amount = value(u.convert(value(callback) * MOLAR_FLOW, u.get_units(outlet)))
                    outlet.set_value(amount)
                    # This conserved outlet becomes an independent feed coordinate downstream.
                    if amount and iscale.get_scaling_factor(outlet) is None:
                        iscale.set_scaling_factor(outlet, 1 / abs(amount))
        except RuntimeError as error:
            # Only replay a refused anchor. The ASL identity guard cannot return
            # the mole fractions that caused its refusal.
            if "phase_boundary_not_differentiable" not in str(error):
                raise
            rows = self._equilibrium
            assert rows is not None
            anchor = eq.solve_equilibrium(self.config.model, rows.problem_at_inputs(rows.problem))
            if anchor.success and anchor.phase_count == 2:
                component = self.config.identity_component
                native = self.config.species.get(component, component)
                j = self.config.model.component_ids.index(native)
                first, second = (anchor.phase_mole_fractions(i)[j] for i in (0, 1))
                gap = rows.minimum_gap
                if first - second <= gap:
                    raise ValueError(
                        f"identity_component {component}: x[{rows.phases[0]}]={first:g}, "
                        f"x[{rows.phases[1]}]={second:g}; required difference > {gap:g}"
                    ) from error
            raise

    def audit(self) -> dict[str, Any]:
        result = super().audit()
        comparisons = {}
        for pair, (outlet, callback) in self.conserved.items():
            check: dict[str, Any] = {}
            try:
                check["flow"] = value(u.convert(outlet, MOLAR_FLOW))
                check["callback"] = callback()
                same = isclose(check["flow"], check["callback"], rel_tol=AMOUNT_RTOL)
                check["status"] = "same" if same else "different"
            except (ValueError, RuntimeError) as error:
                check.update(status="failed", message=str(error))
            comparisons[pair] = check
        result["conserved_outlets"] = comparisons
        return result


@dataclass
class ContactorEquilibrium:
    stages: Any
    imposed: tuple[Pair, ...]
    stoichiometric_submatrix: np.ndarray

    def audit(self) -> dict[Any, dict[str, Any]]:
        """Return each native cold/stability audit and its conserved outlet comparisons (mol/s)."""
        return {index: stage.equilibrium.audit() for index, stage in self.stages.items()}


def require_unstaged(unit: Any) -> None:
    if hasattr(unit, "equilibrium_stages"):
        raise ValueError("MSContactor already has equilibrium stages")


def _stage_specification(spec: Any, t: Any, e: Any, units: Any) -> Any:
    if isinstance(spec, Mapping) or getattr(spec, "is_indexed", lambda: False)():
        spec = spec[t, e]
    return spec * units if check_units_equivalent(spec, u.dimensionless) else spec


def _bind_stage_state(stage: Any, name: str, outlet: Any, attr: str, spec: Any) -> Any:
    state = getattr(outlet, attr, None)
    if state is None:
        return spec
    converted = u.convert(spec, u.get_units(state))
    if state.is_variable_type():
        state.set_value(converted)
    stage.add_component(name, Constraint(expr=state == converted))
    return state


def assemble_stages(
    unit: Any,
    *,
    model: Mixture,
    problem: eq.Problem,
    streams: tuple[str, str],
    native_phase: Mapping[str, str],
    names: dict[str, str],
    phases: Mapping[str, str],
    imposed: list[Pair],
    temperature: Any,
    pressure: Any,
    identity_component: str,
    counter_ion: str | None,
    energy: bool,
    options: Mapping[str, Any],
) -> Any:
    """Build and initialize the stage Block in the aqueous flow order; the caller attaches it to the unit."""
    aqueous, organic = streams
    aqueous_config = unit.config.streams[aqueous]
    time = unit.flowsheet().time
    stages = Block(time, unit.elements, concrete=True)
    order = list(unit.elements)
    if aqueous_config.flow_direction == FlowDirection.backward:
        order.reverse()
    for t, e in product(time, order):
        stage = stages[t, e]
        states = {s: _get_state_blocks(unit, t, e, s) for s in streams}
        aq_in, aq_out, _ = states[aqueous]
        org_out = states[organic][1]
        if energy:
            stage_t = free_stage_temperature(aq_out)
            guess = _stage_specification(temperature, t, e, u.K)
            stage_t.set_value(value(u.convert(guess, u.get_units(stage_t))))
        else:
            stage_t = _bind_stage_state(
                stage, "temperature_specification", aq_out, "temperature", _stage_specification(temperature, t, e, u.K)
            )
        if aqueous_config.has_pressure_balance:
            p_in = aq_in.pressure
            if aqueous_config.has_pressure_change:
                dp = getattr(unit, aqueous + "_deltaP")[t, e]
                p_in = p_in + u.convert(dp, u.get_units(p_in))
            aq_out.pressure.set_value(u.convert(p_in, u.get_units(aq_out.pressure)))
            stage_p = aq_out.pressure
        else:
            stage_p = _bind_stage_state(
                stage, "pressure_specification", aq_out, "pressure", _stage_specification(pressure, t, e, u.Pa)
            )
        _bind_stage_state(stage, "equal_temperature", org_out, "temperature", stage_t)
        _bind_stage_state(stage, "equal_pressure", org_out, "pressure", stage_p)

        feed, outlets = stage_flows(states, phases, names)
        energy_outputs = system_enthalpy_output(stage) if energy else {}
        stage.equilibrium = _StageEquilibrium(
            mode="equilibrium",
            model=model,
            problem=problem,
            species=names,
            composition=feed,
            counter_ion=counter_ion,
            identity_component=identity_component,
            state={"temperature": stage_t, "pressure": stage_p},
            outputs={("phase_comp_amount", (native_phase[s], j)): outlets[s, j] for s, j in imposed} | energy_outputs,
            conserved_outlets={
                (native_phase[s], j): out for (s, j), out in outlets.items() if (s, j) not in imposed
            },
            **options,
        )
        stage.equilibrium.initialize()
        if energy:
            close_energy_balance(
                stage, states, phases=phases, model=model, names=names, counter_ion=counter_ion, options=options
            )
    return stages
