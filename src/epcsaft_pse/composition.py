"""Flowsheet coordinates mapped to the Engine's ordered, unnormalized mole weights."""

import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from epcsaft import Mixture
from pyomo.core.base.units_container import UnitsError  # type: ignore[import-untyped]
from pyomo.environ import units as u  # type: ignore[import-untyped]
from pyomo.environ import value
from pyomo.util.check_units import check_units_equivalent  # type: ignore[import-untyped]

_BASES = {
    "amount": ("mol", u.mol),
    "molar_flow": ("mol/s", u.mol / u.s),
    "mass_flow": ("kg/s", u.kg / u.s),
    "molar_concentration": ("mol/m³", u.mol / u.m**3),
    "mass_concentration": ("kg/m³", u.kg / u.m**3),
    "molality": ("mol/kg", u.mol / u.kg),
}


def magnitude(expr: Any, unit: Any) -> Any:
    """Dimensionless numeric argument in the given unit. Bare inputs are already in it."""
    if check_units_equivalent(expr, u.dimensionless):
        return expr
    return u.convert(expr, to_units=unit) / unit


def _basis(expr: Any, override: str | None) -> str:
    for name, (symbol, unit) in _BASES.items():
        if override is not None:
            if override.replace("m^3", "m³").replace("m3", "m³") in (name, symbol):
                return name
        else:
            try:
                u.convert(expr, to_units=unit)
                return name
            except UnitsError:
                continue
    raise ValueError(
        f"Unsupported composition basis {override or u.get_units(expr)}. Select one of {', '.join(_BASES)}."
    )


def _flowsheet_molar_mass(expr: Any, key: str, supplied: Any) -> Any:
    if supplied is not None and key in supplied:
        return supplied[key]
    if hasattr(expr, "parent_block"):
        owner = expr.parent_block()
        owner_mw = getattr(owner, "mw_comp", None)
        if owner_mw is None:
            owner_mw = getattr(getattr(owner, "params", None), "mw_comp", None)
        if owner_mw is not None and key in owner_mw:
            return owner_mw[key]
    return None


def _molar_mass(expr: Any, key: str, supplied: Any, native: float, *, required: bool = False) -> Any:
    entry = _flowsheet_molar_mass(expr, key, supplied)
    if entry is None:
        if required and native <= 0:
            raise ValueError(f"The Engine has no molar mass for {key}. Supply flowsheet molar_masses")
        return native
    mass = magnitude(entry, u.kg / u.mol)
    mw = value(mass)
    if not math.isfinite(mw) or mw <= 0:
        raise ValueError(f"Molar mass of {key} must be positive, got {mw} kg/mol")
    if native > 0 and abs(mw - native) > 1e-4 * native:
        warnings.warn(
            f"Molar mass of {key} is {mw} kg/mol on the flowsheet and {native} kg/mol in the Engine",
            UserWarning,
            stacklevel=4,
        )
    return mass


def elimination_coefficients(charges: dict[str, int], ion: str | None) -> dict[str, float]:
    """Coefficients of the dependent counter-ion in either native input map."""
    if ion is None:
        return {}
    return {k: -z / charges[ion] for k, z in charges.items() if z and k != ion}


@dataclass
class Composition:
    keys: tuple[str, ...]  # flowsheet keys in Engine order
    supplied: dict[str, Any]  # in a common molar basis
    weights: dict[str, Any]  # electroneutral callback expressions
    charges: dict[str, int]
    counter_ion: str | None
    solvent_index: int | None = None  # Engine position, including the legacy aqueous default

    def imbalance(self) -> float:
        ion = self.counter_ion
        if ion is None:
            return 0.0
        difference = abs(value(self.supplied[ion] - self.weights[ion]))
        denominator = sum(abs(z) * value(self.supplied[k]) for k, z in self.charges.items() if z)
        if denominator > 0:
            return difference / denominator
        return 0.0 if difference == 0 else math.inf


def map_composition(model: Mixture, config: Any) -> tuple[Composition, list[Any]]:
    names = model.component_ids
    by_key = {name: name for name in names} if config.species is None else dict(config.species)
    if len(by_key) != len(names) or set(by_key.values()) != set(names):
        raise ValueError("species must map one-to-one onto the Engine component_ids")
    inverse = {name: key for key, name in by_key.items()}
    keys = tuple(inverse[name] for name in names)
    charges = dict(zip(keys, model.parameters.charge_numbers, strict=True))
    ion = config.counter_ion
    charged = any(charges.values())
    if charged and not charges.get(ion) and (ion is not None or not config._allow_uneliminated_charge):
        raise ValueError("A charged model requires counter_ion naming a charged flowsheet species")
    if not charged and ion is not None:
        raise ValueError("counter_ion requires a charged model")

    if config.feed_controls is not None:
        if (config.mode != "equilibrium" or config.feed_matrix is None or ion is not None
                or config.composition is not None):
            raise ValueError("feed_controls requires a neutral equilibrium feed_matrix in place of composition")
        return Composition(keys, {}, {}, charges, ion), []

    source = config.composition
    prefix = tuple(config.index or ())
    if isinstance(source, Mapping) and prefix:
        raise ValueError("index applies only to an indexed composition component")

    def at(key: str) -> Any:
        return source[(*prefix, key)] if prefix else source[key]

    # The solvent may be absent from a molality stream; classify using a solute.
    solvent = config.solvent if config.solvent is not None else inverse.get("water")
    if solvent is not None and (solvent not in charges or charges[solvent]):
        raise ValueError("solvent must name a neutral flowsheet species")
    solvent_index = keys.index(solvent) if solvent is not None else None
    probe = next((k for k in keys if k != solvent), keys[0])
    basis = _basis(at(probe), config.basis)
    if basis == "molality" and solvent is None:
        raise ValueError("Molality requires a neutral solvent specified by flowsheet key")
    unit = _BASES[basis][1]
    mass_basis = basis in ("mass_flow", "mass_concentration")
    floor = config.ion_floor
    if floor is not None and (not math.isfinite(floor) or floor <= 0):
        raise ValueError("ion_floor must be finite and positive in flowsheet variable units")
    supplied = {}
    floor_variables = []
    for key, mw in zip(keys, model.parameters.molar_masses, strict=True):
        if basis == "molality" and key == solvent:
            if mw <= 0:
                raise ValueError(f"Solvent {key} requires an Engine molar mass for molality")
            owner_expr = source[key] if isinstance(source, Mapping) and key in source else at(probe)
            _molar_mass(owner_expr, key, config.molar_masses, mw)
            supplied[key] = 1.0 / mw
            continue
        expr = at(key)
        if config.basis is None and check_units_equivalent(expr, u.dimensionless):
            raise ValueError(f"Composition of {key} has no basis units")
        weight = magnitude(expr, unit)
        if mass_basis or config.molar_masses is not None:
            mass = _molar_mass(expr, key, config.molar_masses, mw, required=mass_basis)
            if mass_basis:
                weight = weight / mass
        supplied[key] = weight
        if (
            floor is not None
            and charges[key]
            and getattr(expr, "is_variable_type", lambda: False)()
            and (expr.lb is None or expr.lb < floor)
        ):
            floor_variables.append(expr)
    weights = dict(supplied)
    if ion is not None:
        # Match ASL's sequential charge sum even for numeric inputs (Python sum compensates).
        weights[ion] = 0.0
        for k, a in elimination_coefficients(charges, ion).items():
            weights[ion] = weights[ion] + a * supplied[k]
    return Composition(keys, supplied, weights, charges, ion, solvent_index), floor_variables
