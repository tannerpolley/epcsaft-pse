"""Live molar links from IDAES and Pyomo streams to ReaktoroBlock."""

from collections.abc import Mapping
from typing import Any

import idaes.core.util.scaling as iscale  # type: ignore[import-untyped]
import pyomo.environ as p  # type: ignore[import-untyped]
from idaes.core import MaterialFlowBasis  # type: ignore[import-untyped]
from idaes.models.properties.modular_properties.state_definitions import FcTP  # type: ignore[import-untyped]
from pyomo.core.base.units_container import InconsistentUnitsError  # type: ignore[import-untyped]

from ..block import EpcsaftBlockData
from ._deps import require_reaktoro
from .species import ReaktoroBridgeError, _unique

u = p.units
FLOW = u.mol / u.s


def _molar(flow: Any, key: str, masses: Mapping[str, float] | None) -> Any:
    try:
        return u.convert(flow, to_units=FLOW)
    except InconsistentUnitsError as error:
        if masses is None or key not in masses or not masses[key] > 0:
            raise ReaktoroBridgeError(f"{key} needs mol/s or a positive molar mass in kg/mol") from error
        try:
            return u.convert(flow, to_units=u.kg / u.s) / (masses[key] * u.kg / u.mol)
        except InconsistentUnitsError as error:
            raise ReaktoroBridgeError(f"{key} must be a mass or molar flow") from error


def stream_amounts(
    source: Any, names: Mapping[str, str], *, phase: str = "Liq",
    molar_masses: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Map source keys to Reaktoro names using the source package's own mass basis."""
    require_reaktoro()
    _unique(names)
    if isinstance(source, (Mapping, p.Var)):
        return {name: _molar(source[j], j, molar_masses) for j, name in names.items()}
    if source.get_material_flow_basis() == MaterialFlowBasis.mass:
        flows = {j: source.flow_mass_phase_comp[phase, j] / source.params.mw_comp[j] for j in names}
    elif getattr(source.params.config, "state_definition", None) is FcTP and len(source.phase_list) == 1:
        flows = source.flow_mol_comp
    else:
        flows = {j: source.flow_mol_phase_comp[phase, j] for j in names}
    return {name: _molar(flows[j], j, None) for j, name in names.items()}


def aqueous_phase(
    parent: Any, amounts: Mapping[str, Any], *, name: str = "reaktoro_inlet",
    activity_model: Any = "ActivityModelPitzer", **extra: Any,
) -> dict[str, Any]:
    """Expose only mol/s variables. Each expression adds one variable and one equality."""
    require_reaktoro()
    composition = {j: _molar(flow, j, None) for j, flow in amounts.items()}
    links = {j: expr for j, expr in composition.items() if not expr.is_variable_type()}
    if links:
        initial = {j: p.value(expr) for j, expr in links.items()}
        inlet = p.Var(list(links), initialize=initial, units=FLOW)
        parent.add_component(name, inlet)
        constraints = p.Constraint(list(links), rule=lambda _, j: inlet[j] == links[j])
        parent.add_component(name + "_link", constraints)
        for j, val in initial.items():
            scale = 1 / max(abs(val), 1e-8)
            iscale.set_scaling_factor(inlet[j], scale)
            iscale.constraint_scaling_transform(constraints[j], scale)
            composition[j] = inlet[j]
    return {**extra, "composition": composition, "convert_to_rkt_species": False, "activity_model": activity_model}


def initialize_coupled(*blocks: Any) -> None:
    """Initialize Engine states before the Reaktoro grey boxes that consume them."""
    require_reaktoro()
    for block in sorted(blocks, key=lambda b: not isinstance(b, EpcsaftBlockData)):
        block.initialize()
