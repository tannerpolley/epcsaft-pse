"""Flow basis of the stage: each native record holds one second of molar flows."""

from collections.abc import Mapping
from typing import Any

from idaes.core import MaterialFlowBasis  # type: ignore[import-untyped]
from pyomo.environ import units as u  # type: ignore[import-untyped]

MOLAR_FLOW = u.mol / u.s


def require_steady_molar(unit: Any) -> None:
    if unit.config.dynamic or unit.flow_basis != MaterialFlowBasis.molar:
        raise ValueError("Stage equilibrium requires a steady-state molar-flow MSContactor")


def stage_flows(
    states: Mapping[str, tuple[Any, Any, Any]], phases: Mapping[str, str], names: Mapping[str, str]
) -> tuple[dict[str, Any], dict[tuple[str, str], Any]]:
    """Return the stage feed (inlet plus side, mol/s) and the outlet flow terms by (stream, component)."""
    feed = dict.fromkeys(names, 0 * MOLAR_FLOW)
    outlets = {}
    for s, (inlet, outlet, side) in states.items():
        for j in outlet.component_list:
            phase = phases[s]
            for state in (inlet, side):
                if state is not None:
                    feed[j] += u.convert(state.get_material_flow_terms(phase, j), MOLAR_FLOW)
            outlets[s, j] = outlet.get_material_flow_terms(phase, j)
    return feed, outlets
