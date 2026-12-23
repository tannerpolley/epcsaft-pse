"""Flow basis of the stage: each native record holds one second of molar flows."""

import math
from collections import Counter
from collections.abc import Mapping
from typing import Any

from epcsaft import Mixture
from idaes.core import MaterialFlowBasis  # type: ignore[import-untyped]
from pyomo.core.base.units_container import UnitsError  # type: ignore[import-untyped]
from pyomo.environ import units as u  # type: ignore[import-untyped]
from pyomo.environ import value
from pyomo.util.check_units import check_units_equivalent  # type: ignore[import-untyped]

from ..composition import magnitude

MOLAR_FLOW = u.mol / u.s
MASS_FLOW = u.kg / u.s
MOLAR_MASS = u.kg / u.mol


def admit_flow_basis(unit: Any, *, fixed_volume: bool = False) -> Any:
    """Validate steady-state molar or mass material flows on ``unit``."""
    if fixed_volume:
        if unit.config.dynamic or unit.config.has_holdup:
            raise ValueError("Fixed volume requires MSContactor(dynamic=False, has_holdup=False)")
        if any(cfg.has_pressure_balance for cfg in unit.config.streams.values()):
            raise ValueError("Fixed volume requires has_pressure_balance=False on both streams")
        if unit.config.heterogeneous_reactions is not None:
            raise ValueError("Fixed volume does not admit a heterogeneous_reactions package")
    if unit.config.dynamic or unit.flow_basis not in (MaterialFlowBasis.molar, MaterialFlowBasis.mass):
        raise ValueError("Stage equilibrium requires a steady-state molar- or mass-flow MSContactor")
    for s in unit.streams:
        sample = next(iter(getattr(unit, s).values()))
        if sample.get_material_flow_basis() != unit.flow_basis:
            raise ValueError(f"Stream {s} material flow basis does not match unit flow basis {unit.flow_basis}")
    return unit.flow_basis


def require_steady_molar(unit: Any) -> None:
    if unit.config.dynamic or unit.flow_basis != MaterialFlowBasis.molar:
        raise ValueError("Stage equilibrium requires a steady-state molar-flow MSContactor")


def parse_molar_mass(key: str, entry: Any) -> float:
    try:
        mw = float(value(magnitude(entry, MOLAR_MASS)))
    except UnitsError as error:
        raise ValueError(f"Molar mass of {key} must use kg/mol units, got {u.get_units(entry)}") from error
    if not math.isfinite(mw) or mw <= 0:
        raise ValueError(f"Molar mass of {key} must be positive and finite, got {mw} kg/mol")
    return mw


def _stream_component_mass(sample: Any, params: Any, j: str) -> Any:
    for owner in (sample, params):
        table = owner.component("mw_comp") if hasattr(owner, "component") else None
        if table is None:
            table = getattr(owner, "__dict__", {}).get("mw_comp")
        if table is not None and j in table:
            return table[j]
    if hasattr(params, "get_component"):
        comp = params.get_component(j)
        if comp is not None and hasattr(comp, "component"):
            return comp.component("mw")
    return None


def component_molar_masses(
    model: Mixture | None,
    names: Mapping[str, str],
    supplied: Mapping[str, Any] | None = None,
    *,
    stream_masses: Mapping[str, float] | None = None,
    required: bool = True,
) -> dict[str, float]:
    """Resolve physical species molar masses (kg/mol) keyed by flowsheet component."""
    if supplied is not None and (extra := set(supplied) - set(names)):
        raise ValueError(f"Unknown molar_masses components: {sorted(extra)}")
    native_mw = (
        dict(zip(model.component_ids, model.parameters.molar_masses, strict=True))
        if model is not None
        else {}
    )
    resolved: dict[str, float] = {}
    streams_mw = stream_masses or {}
    counts = Counter(names.values())
    alias_masses: dict[str, list[float]] = {}
    for j, native in names.items():
        sup_val = parse_molar_mass(j, supplied[j]) if supplied is not None and j in supplied else None
        stm_val = streams_mw.get(j)
        if counts[native] > 1:
            values = alias_masses.setdefault(native, [])
            values.extend(m for m in (stm_val, sup_val, native_mw.get(native)) if m and m > 0 and math.isfinite(m))
            if values and not math.isclose(min(values), max(values), rel_tol=1e-12):
                raise ValueError(f"Conflicting molar masses for aliases of {native!r} (kg/mol): {values}")
        if stm_val is not None and sup_val is not None and not math.isclose(stm_val, sup_val, rel_tol=1e-12):
            raise ValueError(
                f"Supplied molar_masses[{j!r}]={sup_val:g} kg/mol conflicts with stream mw_comp {stm_val:g} kg/mol"
            )
        if stm_val is not None:
            resolved[j] = stm_val
        elif sup_val is not None:
            resolved[j] = sup_val
        elif (mw := native_mw.get(native, 0.0)) > 0 and math.isfinite(mw):
            resolved[j] = float(mw)
        elif required:
            raise ValueError(f"Missing molar mass for {j} ({native}); supply stream mw_comp or molar_masses in kg/mol")
    return resolved


def resolve_molar_masses(
    unit: Any,
    streams: tuple[str, str],
    model: Mixture,
    names: Mapping[str, str],
    supplied: Mapping[str, Any] | None = None,
    *,
    settling: bool,
) -> dict[str, float] | None:
    """Resolve kg/mol for mass conversion or liquid settling."""
    stream_masses: dict[str, float] = {}
    for s in streams:
        states = getattr(unit, s)
        sample = next(iter(states.values()))
        params = states.params
        for j in states.component_list:
            raw = _stream_component_mass(sample, params, j)
            if raw is not None:
                mw = parse_molar_mass(j, raw)
                if j in stream_masses and not math.isclose(stream_masses[j], mw, rel_tol=1e-12):
                    raise ValueError(
                        f"Streams declare conflicting molar masses for {j}: {stream_masses[j]:g} vs {mw:g} kg/mol"
                    )
                stream_masses[j] = mw
    is_mass = unit.flow_basis == MaterialFlowBasis.mass
    if not is_mass and not settling and supplied is None and len(names) == len(set(names.values())):
        return None
    masses = component_molar_masses(model, names, supplied, stream_masses=stream_masses, required=is_mass)
    return masses if is_mass or settling else None


def to_molar_flow(term: Any, j: str, molar_masses: Mapping[str, float] | None = None) -> Any:
    """Project a stream material-flow term onto mol/s."""
    if molar_masses is None:
        return u.convert(term, MOLAR_FLOW)
    return u.convert(term, MASS_FLOW) / (molar_masses[j] * MOLAR_MASS)


def from_molar_amount(
    amount: Any, j: str, target_units: Any, molar_masses: Mapping[str, float] | None = None
) -> Any:
    """Project a one-second molar amount onto a stream port's flow units."""
    rate = amount * MOLAR_FLOW if molar_masses is None else amount * (molar_masses[j] * MASS_FLOW)
    if target_units is None or check_units_equivalent(target_units, u.dimensionless):
        return amount if molar_masses is None else amount * molar_masses[j]
    return u.convert(rate, target_units)


def stage_flows(
    states: Mapping[str, tuple[Any, Any, Any]],
    phases: Mapping[str, str],
    names: Mapping[str, str],
    molar_masses: Mapping[str, float] | None = None,
    stage_key: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], dict[tuple[str, str], Any]]:
    """Return the stage feed (inlet plus side, mol/s) and the outlet flow terms by (stream, component)."""
    keys = stage_key if stage_key is not None else {j: j for j in names}
    feed = dict.fromkeys(keys.values(), 0 * MOLAR_FLOW)
    outlets = {}
    for s, (inlet, outlet, side) in states.items():
        phase = phases[s]
        for j in outlet.component_list:
            for state in (inlet, side):
                if state is not None:
                    feed[keys[j]] += to_molar_flow(state.get_material_flow_terms(phase, j), j, molar_masses)
            outlets[s, j] = outlet.get_material_flow_terms(phase, j)
    return feed, outlets
