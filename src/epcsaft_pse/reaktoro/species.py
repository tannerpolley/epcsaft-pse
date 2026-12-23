"""Species identities and signed molar balances at the Engine/Reaktoro boundary."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import fsum
from typing import Any

from epcsaft import Mixture

from ._deps import require_reaktoro


class ReaktoroBridgeError(ValueError):
    """The declared species, units or reference states are incompatible."""


@dataclass(frozen=True)
class SpeciesMap:
    """Reaktoro names to Engine IDs, with water molar masses in kg/mol."""

    engine: Mapping[str, str]
    elements: Mapping[str, Mapping[str, float]]
    charges: Mapping[str, float]
    water: tuple[str, float, float]
    database: str


def _lookup(database: Any, name: str) -> Any:
    try:
        return database.species().getWithName(name)
    except RuntimeError as error:
        raise ReaktoroBridgeError(f"Unknown Reaktoro species {name!r}") from error


def _elements(species: Any) -> dict[str, float]:
    composition = species.elements()
    return dict(zip(composition.symbols(), composition.coefficients(), strict=True))


def _unique(mapping: Mapping[str, str]) -> None:
    if len(set(mapping.values())) != len(mapping):
        raise ReaktoroBridgeError("Species mapping must be one-to-one")


def species_map(
    database: Any, model: Mixture, mapping: Mapping[str, str], *, water: str = "H2O"
) -> SpeciesMap:
    """Validate the Engine species bijection. Exchange water as moles even when the masses differ."""
    require_reaktoro()
    _unique(mapping)
    if water not in mapping:
        raise ReaktoroBridgeError(f"Missing water species {water!r}")
    ids = model.component_ids
    species = {key: _lookup(database, key) for key in mapping}
    charges = {key: sp.charge() for key, sp in species.items()}
    for key, component in mapping.items():
        if component not in ids:
            raise ReaktoroBridgeError(f"Unknown Engine species {component!r}")
        if charges[key] != model.parameters.charge_numbers[ids.index(component)]:
            raise ReaktoroBridgeError(f"Charge mismatch for {key!r} and {component!r}")
    if missing := set(ids) - set(mapping.values()):
        raise ReaktoroBridgeError(f"Unmapped Engine species: {sorted(missing)}")
    masses = model.parameters.molar_masses
    mass = masses[ids.index(mapping[water])] if masses is not None else None
    if mass is None or not mass > 0 or _elements(species[water]) != {"H": 2, "O": 1}:
        raise ReaktoroBridgeError("Water requires H2O and a positive Engine molar mass")
    return SpeciesMap(
        dict(mapping), {key: _elements(sp) for key, sp in species.items()}, charges,
        (water, mass, species[water].molarMass()), type(database).__name__,
    )


def element_amounts(
    amounts: Mapping[str, float], database: Any, names: Mapping[str, str] | None = None
) -> dict[str, float]:
    """Project molar amounts using database identities or chemical modifier formulas."""
    rkt = require_reaktoro()
    from reaktoro_pse.core.util_classes.rkt_inputs import specie_to_rkt_species  # type: ignore[import-untyped]

    terms: dict[str, list[float]] = {}
    for key, amount in amounts.items():
        if names is not None:
            elements = _elements(_lookup(database, names[key]))
        else:
            try:
                name = specie_to_rkt_species(key)
            except TypeError:
                try:
                    elements = _elements(_lookup(database, key))
                except ReaktoroBridgeError:
                    elements = dict(rkt.ChemicalFormula(key).elements())
            else:
                elements = _elements(_lookup(database, name))
        for symbol, coefficient in elements.items():
            terms.setdefault(symbol, []).append(coefficient * amount)
    return {symbol: fsum(values) for symbol, values in terms.items()}


@dataclass(frozen=True)
class Balance:
    """Signed inlet minus outlet, or net charge, and its flow scale."""

    residual_mol_s: float
    scale_mol_s: float


def charge_balance(terms: Iterable[float]) -> Balance:
    """Sum signed charge flows, scaled by the total absolute charged flow."""
    flows = tuple(terms)
    return Balance(fsum(flows), fsum(map(abs, flows)))
